"""Bounded contact-feedback recovery environment around the DMP-IK plan.

This environment is simulation-only.  The policy action is never an absolute
robot command: it is clipped, smoothed, multiplied by a phase envelope, and
added to the audited 14-joint DMP-IK reference inside MuJoCo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from hybrid_control import AbsoluteJointTargetPlan
from .mujoco_replay import (
    CUP_HEIGHT_M,
    CUP_REFERENCE_CENTER_Z_M,
    DEFAULT_PRIOR,
    MujocoReplayConfig,
    TABLE_TOP_WORLD_Z_M,
    _hand_contact_forces,
    _reset_episode,
    build_model,
)


EMPTY_CUP_MASS_KG = 0.1547
FILLED_CUP_MASS_KG = 0.4491


def _cup_inertia(mass_kg: float) -> np.ndarray:
    radius = 0.0475
    i_xy = mass_kg * (3.0 * radius**2 + CUP_HEIGHT_M**2) / 12.0
    i_z = 0.5 * mass_kg * radius**2
    return np.asarray((i_xy, i_xy, i_z), dtype=np.float64)


class G1MujocoRecoveryEnv(gym.Env[np.ndarray, np.ndarray]):
    """20 Hz residual-control task with 120 Hz MuJoCo physics.

    Observation order is recorded in :attr:`observation_names`.  It contains
    no RGB or privileged object identity; all values are proprioception,
    simulated metric cup state, or actual MuJoCo contact forces.  This makes
    the experiment a contact-recovery ablation, not a deployable perception
    policy.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        plan_path: str | Path,
        prior_path: str | Path = DEFAULT_PRIOR,
        cup_mass_kg: float = EMPTY_CUP_MASS_KG,
        randomize_cup_mass: bool = False,
        hand_cup_friction: float = 0.94,
        randomize_hand_cup_friction: bool = False,
        hand_cup_friction_range: tuple[float, float] = (0.80, 0.94),
        cup_x_m: float = 0.430,
        cup_y_m: float = 0.0275,
        cup_jitter_m: float = 0.005,
        table_clearance_m: float = 0.28,
        seed: int = 73,
        policy_hz: float = 20.0,
        residual_limit_rad: float = 0.06,
        action_smoothing: float = 0.65,
        evaluate_full_sequence: bool = False,
        max_contact_penetration_m: float = 0.006,
    ) -> None:
        super().__init__()
        if policy_hz <= 0.0:
            raise ValueError("policy_hz must be positive")
        if not 0.0 < residual_limit_rad <= 0.08:
            raise ValueError("residual_limit_rad must be in (0, 0.08]")
        if not 0.0 <= action_smoothing < 1.0:
            raise ValueError("action_smoothing must be in [0, 1)")
        if not 0.001 <= max_contact_penetration_m <= 0.020:
            raise ValueError("max_contact_penetration_m must be in [0.001, 0.020]")
        friction_low, friction_high = map(float, hand_cup_friction_range)
        if not 0.05 <= hand_cup_friction <= 3.0:
            raise ValueError("hand_cup_friction must be in [0.05, 3.0]")
        if not 0.05 <= friction_low <= friction_high <= 3.0:
            raise ValueError("invalid hand_cup_friction_range")
        self.plan_path = Path(plan_path).expanduser().resolve()
        self.prior_path = Path(prior_path).expanduser().resolve()
        self.plan = AbsoluteJointTargetPlan.load(self.plan_path)
        self.prior = json.loads(self.prior_path.read_text(encoding="utf-8"))
        self.cup_mass_kg = float(cup_mass_kg)
        self.randomize_cup_mass = bool(randomize_cup_mass)
        self.hand_cup_friction = float(hand_cup_friction)
        self.randomize_hand_cup_friction = bool(randomize_hand_cup_friction)
        self.hand_cup_friction_range = (friction_low, friction_high)
        self.cup_x_m = float(cup_x_m)
        self.cup_y_m = float(cup_y_m)
        self.cup_jitter_m = float(cup_jitter_m)
        self.table_clearance_m = float(table_clearance_m)
        self.residual_limit_rad = float(residual_limit_rad)
        self.action_smoothing = float(action_smoothing)
        self.evaluate_full_sequence = bool(evaluate_full_sequence)
        self.max_contact_penetration_m = float(max_contact_penetration_m)
        replay = MujocoReplayConfig(
            plan_path=self.plan_path,
            prior_path=self.prior_path,
            cup_mass_kg=self.cup_mass_kg,
            cup_variant=(
                "empty"
                if abs(self.cup_mass_kg - EMPTY_CUP_MASS_KG) < 1.0e-6
                else "filled"
            ),
            cup_x_m=self.cup_x_m,
            cup_y_m=self.cup_y_m,
            cup_jitter_m=self.cup_jitter_m,
            table_clearance_m=self.table_clearance_m,
            hand_cup_friction=self.hand_cup_friction,
        )
        replay.validate()
        self.bundle = build_model(replay, self.plan)
        self.model = self.bundle.model
        requested_steps = (1.0 / policy_hz) / self.model.opt.timestep
        self.physics_steps_per_action = int(round(requested_steps))
        if self.physics_steps_per_action < 1 or not np.isclose(
            requested_steps, self.physics_steps_per_action, atol=1.0e-8
        ):
            raise ValueError("policy_hz must divide the MuJoCo physics rate exactly")
        self.policy_dt_s = self.physics_steps_per_action * self.model.opt.timestep

        self.phase_time = {
            item["phase"]: float(item["time_s"])
            for item in self.prior["timeline"]
        }
        self.place_time_s = float(self.prior["placement_repair"]["place_time_s"])
        self.retrieval_end_time_s = self.phase_time["lower_start"]
        self.episode_duration_s = (
            self.phase_time["release"]
            if self.evaluate_full_sequence
            else self.retrieval_end_time_s
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(14,), dtype=np.float32)
        self.observation_names = (
            "phase_sin",
            "phase_cos",
            *(f"tracking_error/{name}" for name in self.plan.joint_names),
            *(f"joint_velocity/{name}" for name in self.plan.joint_names),
            "cup_dx",
            "cup_dy",
            "cup_dz",
            "cup_qw",
            "cup_qx",
            "cup_qy",
            "cup_qz",
            "cup_vx",
            "cup_vy",
            "cup_vz",
            "cup_wx",
            "cup_wy",
            "cup_wz",
            "left_contact_force",
            "right_contact_force",
            "bilateral_once",
            "lifted_once",
            "cup_mass",
            *(f"previous_action/{name}" for name in self.plan.joint_names),
        )
        self.observation_space = spaces.Box(
            -np.inf,
            np.inf,
            shape=(len(self.observation_names),),
            dtype=np.float32,
        )
        self.np_random = np.random.default_rng(seed)
        self.data: mujoco.MjData | None = None
        self.filtered_action = np.zeros(14, dtype=np.float64)
        self.recovery_exit_action = np.zeros(14, dtype=np.float64)
        self.cup_start = np.zeros(3, dtype=np.float64)
        self.bilateral_once = False
        self.lifted_once = False
        self.max_lift_m = 0.0
        self.success_hold_s = 0.0
        self.retrieval_succeeded = False
        self.retrieval_success_time_s: float | None = None
        self.non_hand_contact_steps = 0
        self.max_left_force_n = 0.0
        self.max_right_force_n = 0.0
        self.max_penetration_m = 0.0
        self.max_hand_cup_penetration_m = 0.0
        self.upright_ever_failed = False
        self.current_mass_kg = self.cup_mass_kg
        self.current_hand_cup_friction = self.hand_cup_friction

    def _set_cup_mass(self, mass_kg: float) -> None:
        self.current_mass_kg = float(mass_kg)
        self.model.body_mass[self.bundle.cup_body_id] = self.current_mass_kg
        self.model.body_inertia[self.bundle.cup_body_id] = _cup_inertia(
            self.current_mass_kg
        )

    def _set_hand_cup_friction(self, coefficient: float) -> None:
        self.current_hand_cup_friction = float(coefficient)
        if self.model.npair != 6:
            raise RuntimeError("recovery model is missing six explicit hand-cup pairs")
        self.model.pair_friction[:, 0] = self.current_hand_cup_friction
        self.model.pair_friction[:, 1] = self.current_hand_cup_friction

    def _residual_envelope(self, time_s: float) -> float:
        contact = self.phase_time["contact"]
        hold = self.phase_time["bilateral_hold"]
        if time_s <= contact:
            return 0.0
        if time_s < hold:
            fraction = (time_s - contact) / (hold - contact)
            return float(fraction * fraction * (3.0 - 2.0 * fraction))
        return 1.0

    def _desired_lift_m(self, time_s: float) -> float:
        lift_start = self.phase_time["lift_start"]
        lower_start = self.phase_time["lower_start"]
        if time_s <= lift_start:
            return 0.0
        if time_s < lower_start:
            return 0.15 * (time_s - lift_start) / (lower_start - lift_start)
        if time_s < self.place_time_s:
            return 0.15 * (1.0 - (time_s - lower_start) / (
                self.place_time_s - lower_start
            ))
        return 0.0

    def _handoff_action(self, time_s: float) -> np.ndarray:
        """Fade retrieval residual out before nominal lowering begins."""
        lower_start = self.phase_time["lower_start"]
        success_time = self.retrieval_success_time_s
        if success_time is None or time_s >= lower_start:
            return np.zeros_like(self.recovery_exit_action)
        fraction = np.clip(
            (time_s - success_time) / max(lower_start - success_time, 1.0e-6),
            0.0,
            1.0,
        )
        smooth = fraction * fraction * (3.0 - 2.0 * fraction)
        return (1.0 - smooth) * self.recovery_exit_action

    def _metrics(self) -> dict[str, Any]:
        if self.data is None:
            raise RuntimeError("environment must be reset before use")
        left_force, right_force, non_hand, penetration, _ = _hand_contact_forces(
            self.bundle, self.data
        )
        cup_position = self.data.xpos[self.bundle.cup_body_id].copy()
        cup_rotation = self.data.xmat[self.bundle.cup_body_id].reshape(3, 3)
        upright = float(cup_rotation[2, 2])
        lift = float(cup_position[2] - CUP_REFERENCE_CENTER_Z_M)
        bilateral = left_force > 1.0 and right_force > 1.0
        placement_error = float(np.linalg.norm(cup_position - self.cup_start))
        cup_speed = float(
            np.linalg.norm(
                self.data.qvel[
                    self.bundle.cup_dof_address : self.bundle.cup_dof_address + 3
                ]
            )
        )
        hand_cup_penetration = 0.0
        hand_geom_ids = self.bundle.left_hand_geom_ids.union(
            self.bundle.right_hand_geom_ids
        )
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair.intersection(self.bundle.cup_geom_ids) and pair.intersection(
                hand_geom_ids
            ):
                hand_cup_penetration = max(
                    hand_cup_penetration, max(0.0, -float(contact.dist))
                )
        return {
            "left_force_n": left_force,
            "right_force_n": right_force,
            "non_hand_contacts": non_hand,
            "penetration_m": penetration,
            "hand_cup_penetration_m": hand_cup_penetration,
            "cup_position_m": cup_position,
            "upright": upright,
            "lift_m": lift,
            "bilateral": bilateral,
            "placement_error_m": placement_error,
            "cup_speed_m_s": cup_speed,
        }

    def _observation(self, metrics: dict[str, Any]) -> np.ndarray:
        if self.data is None:
            raise RuntimeError("environment must be reset before use")
        phase = np.clip(self.data.time / self.retrieval_end_time_s, 0.0, 1.0)
        base_target = self.plan.sample(min(self.data.time, self.plan.time_s[-1]))
        actual = self.data.qpos[self.bundle.arm_qpos_addresses]
        tracking_error = np.clip((actual - base_target) / 0.15, -4.0, 4.0)
        velocity = np.clip(
            self.data.qvel[self.bundle.arm_dof_addresses] / 8.0, -4.0, 4.0
        )
        cup_position = np.asarray(metrics["cup_position_m"], dtype=np.float64)
        cup_displacement = np.clip((cup_position - self.cup_start) / 0.20, -4.0, 4.0)
        quat = self.data.xquat[self.bundle.cup_body_id].copy()
        linear_velocity = np.clip(
            self.data.qvel[
                self.bundle.cup_dof_address : self.bundle.cup_dof_address + 3
            ]
            / 2.0,
            -4.0,
            4.0,
        )
        angular_velocity = np.clip(
            self.data.qvel[
                self.bundle.cup_dof_address + 3 : self.bundle.cup_dof_address + 6
            ]
            / 8.0,
            -4.0,
            4.0,
        )
        forces = np.clip(
            np.asarray(
                (metrics["left_force_n"], metrics["right_force_n"]),
                dtype=np.float64,
            )
            / 20.0,
            0.0,
            4.0,
        )
        mass_feature = (self.current_mass_kg - EMPTY_CUP_MASS_KG) / (
            FILLED_CUP_MASS_KG - EMPTY_CUP_MASS_KG
        )
        observation = np.concatenate(
            (
                (np.sin(2.0 * np.pi * phase), np.cos(2.0 * np.pi * phase)),
                tracking_error,
                velocity,
                cup_displacement,
                quat,
                linear_velocity,
                angular_velocity,
                forces,
                (float(self.bilateral_once), float(self.lifted_once), mass_feature),
                self.filtered_action,
            )
        ).astype(np.float32)
        if not np.isfinite(observation).all():
            raise RuntimeError("recovery observation contains NaN or infinity")
        return observation

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        mass = self.cup_mass_kg
        if self.randomize_cup_mass:
            mass = float(
                self.np_random.choice((EMPTY_CUP_MASS_KG, FILLED_CUP_MASS_KG))
            )
        self._set_cup_mass(mass)
        coefficient = self.hand_cup_friction
        if self.randomize_hand_cup_friction:
            coefficient = float(
                self.np_random.uniform(*self.hand_cup_friction_range)
            )
        self._set_hand_cup_friction(coefficient)
        jitter = self.np_random.uniform(-self.cup_jitter_m, self.cup_jitter_m, 2)
        cup_x = self.cup_x_m + float(jitter[0])
        cup_y = self.cup_y_m + float(jitter[1])
        self.data = _reset_episode(self.bundle, self.plan, cup_x, cup_y)
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.filtered_action.fill(0.0)
        self.recovery_exit_action.fill(0.0)
        self.cup_start[:] = (cup_x, cup_y, CUP_REFERENCE_CENTER_Z_M)
        self.bilateral_once = False
        self.lifted_once = False
        self.max_lift_m = 0.0
        self.success_hold_s = 0.0
        self.retrieval_succeeded = False
        self.retrieval_success_time_s = None
        self.non_hand_contact_steps = 0
        self.max_left_force_n = 0.0
        self.max_right_force_n = 0.0
        self.max_penetration_m = 0.0
        self.max_hand_cup_penetration_m = 0.0
        self.upright_ever_failed = False
        metrics = self._metrics()
        return self._observation(metrics), {
            "cup_spawn_xy_m": [cup_x, cup_y],
            "cup_mass_kg": self.current_mass_kg,
            "hand_cup_friction": self.current_hand_cup_friction,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.data is None:
            raise RuntimeError("environment must be reset before stepping")
        requested = np.asarray(action, dtype=np.float64)
        if requested.shape != (14,) or not np.isfinite(requested).all():
            raise ValueError("recovery action must be a finite 14-vector")
        requested = np.clip(requested, -1.0, 1.0)
        self.filtered_action = (
            self.action_smoothing * self.filtered_action
            + (1.0 - self.action_smoothing) * requested
        )
        metrics: dict[str, Any] | None = None
        invalid_retrieval_contact = False
        lost_upright = False
        excessive_penetration = False
        dropped = False
        for _ in range(self.physics_steps_per_action):
            command_time = min(self.data.time, self.plan.time_s[-1])
            target = self.plan.sample(command_time)
            # The policy is retrieval-only.  Once retrieval is certified,
            # full-sequence evaluation returns to the audited nominal plan for
            # lower/return/release instead of letting PPO alter those actions.
            residual_action = (
                self._handoff_action(self.data.time)
                if self.retrieval_succeeded
                else self.filtered_action
            )
            target = target + (
                self._residual_envelope(self.data.time)
                * self.residual_limit_rad
                * residual_action
            )
            self.data.ctrl[self.bundle.arm_actuator_ids] = target
            mujoco.mj_step(self.model, self.data)
            metrics = self._metrics()
            time_s = float(self.data.time)
            bilateral = bool(metrics["bilateral"])
            lift = float(metrics["lift_m"])
            if (
                self.phase_time["bilateral_hold"]
                <= time_s
                < self.phase_time["release"]
            ):
                self.bilateral_once |= bilateral
            if self.phase_time["lift_start"] <= time_s < self.retrieval_end_time_s:
                self.lifted_once |= lift >= 0.10 and bilateral
            self.max_lift_m = max(self.max_lift_m, lift)
            self.max_left_force_n = max(
                self.max_left_force_n, metrics["left_force_n"]
            )
            self.max_right_force_n = max(
                self.max_right_force_n, metrics["right_force_n"]
            )
            self.max_penetration_m = max(
                self.max_penetration_m, metrics["penetration_m"]
            )
            self.max_hand_cup_penetration_m = max(
                self.max_hand_cup_penetration_m,
                metrics["hand_cup_penetration_m"],
            )
            excessive_penetration = (
                metrics["hand_cup_penetration_m"]
                > self.max_contact_penetration_m
            )

            # Retrieval safety is evaluated at the 120 Hz physics rate, not
            # just at the end of each 20 Hz policy interval.
            if not self.retrieval_succeeded and time_s < self.retrieval_end_time_s:
                self.non_hand_contact_steps += int(
                    metrics["non_hand_contacts"] > 0
                )
                self.upright_ever_failed |= metrics["upright"] < 0.85
                retrieval_hold = (
                    time_s >= self.phase_time["lift_start"]
                    and lift >= 0.10
                    and self.non_hand_contact_steps == 0
                    and not self.upright_ever_failed
                    and metrics["upright"] > 0.85
                    and metrics["cup_speed_m_s"] < 0.25
                    and bilateral
                )
                self.success_hold_s = (
                    self.success_hold_s + self.model.opt.timestep
                    if retrieval_hold
                    else 0.0
                )
                if self.success_hold_s >= 0.30:
                    self.retrieval_succeeded = True
                    self.retrieval_success_time_s = time_s
                    self.recovery_exit_action[:] = self.filtered_action
                    self.filtered_action.fill(0.0)
                invalid_retrieval_contact = metrics["non_hand_contacts"] > 0
                lost_upright = metrics["upright"] < 0.85
                dropped = (
                    metrics["cup_position_m"][2] < 0.77
                    or metrics["cup_position_m"][0] < 0.15
                    or metrics["cup_position_m"][0] > 0.75
                    or abs(metrics["cup_position_m"][1]) > 0.36
                    or metrics["upright"] < 0.10
                )
                if (
                    invalid_retrieval_contact
                    or lost_upright
                    or excessive_penetration
                    or dropped
                ):
                    break
                if self.retrieval_succeeded and not self.evaluate_full_sequence:
                    break
            elif self.evaluate_full_sequence and excessive_penetration:
                # Retrieval may be complete, but the lower/return/release
                # continuation must not drive a hand through the cup.
                break

        if metrics is None:
            raise RuntimeError("recovery physics step produced no metrics")
        time_s = float(self.data.time)
        bilateral = bool(metrics["bilateral"])
        lift = float(metrics["lift_m"])
        retrieval_failed = bool(
            dropped
            or invalid_retrieval_contact
            or lost_upright
            or excessive_penetration
        )
        retrieval_timeout = bool(
            time_s >= self.retrieval_end_time_s and not self.retrieval_succeeded
        )
        sequence_completed = bool(
            self.evaluate_full_sequence
            and time_s >= self.episode_duration_s - self.model.opt.timestep
        )
        success = bool(
            self.retrieval_succeeded
            and (sequence_completed if self.evaluate_full_sequence else True)
        )
        terminated = bool(
            retrieval_failed
            or retrieval_timeout
            or success
        )
        truncated = False

        desired_lift = self._desired_lift_m(time_s)
        desired_position = self.cup_start.copy()
        desired_position[2] += desired_lift
        trajectory_error = float(
            np.linalg.norm(metrics["cup_position_m"] - desired_position)
        )
        upright_quality = np.exp(-8.0 * max(0.0, 1.0 - metrics["upright"]))
        trajectory_quality = np.exp(-35.0 * trajectory_error)
        contact_score = 0.5 * float(metrics["left_force_n"] > 1.0) + 0.5 * float(
            metrics["right_force_n"] > 1.0
        )
        if time_s < self.phase_time["bilateral_hold"]:
            reward = 0.75 * upright_quality + 0.75 * trajectory_quality
        elif time_s < self.phase_time["lift_start"]:
            reward = (
                0.50 * upright_quality
                + 0.50 * contact_score
                + 2.00 * upright_quality * contact_score * trajectory_quality
            )
        else:
            # Multiplication prevents a policy from trading away lift or
            # bilateral contact merely to keep an untouched cup upright.
            reward = (
                0.50 * upright_quality
                + 0.50 * contact_score
                + 4.00 * upright_quality * contact_score * trajectory_quality
            )
        reward -= 0.015 * float(np.mean(np.square(self.filtered_action)))
        reward -= 0.025 * float(metrics["non_hand_contacts"] > 0)
        reward -= 0.20 * (
            metrics["hand_cup_penetration_m"] / self.max_contact_penetration_m
        ) ** 2
        reward -= 0.002 * (
            max(0.0, metrics["left_force_n"] - 20.0)
            + max(0.0, metrics["right_force_n"] - 20.0)
        )
        if success:
            reward += 250.0
        elif retrieval_failed:
            reward -= 50.0

        info: dict[str, Any] = {
            "success": success,
            "upright": metrics["upright"],
            "lift_m": lift,
            "bilateral": bilateral,
            "placement_error_m": metrics["placement_error_m"],
        }
        if terminated or truncated:
            info["episode_metrics"] = {
                "success": success,
                "bilateral_once": self.bilateral_once,
                "lifted_once": self.lifted_once,
                "max_lift_m": self.max_lift_m,
                "final_upright": metrics["upright"],
                "final_placement_error_m": metrics["placement_error_m"],
                "final_cup_speed_m_s": metrics["cup_speed_m_s"],
                "final_bilateral_contact": bilateral,
                "non_hand_contact_steps": self.non_hand_contact_steps,
                "max_left_hand_contact_force_n": self.max_left_force_n,
                "max_right_hand_contact_force_n": self.max_right_force_n,
                "max_cup_contact_penetration_m": self.max_penetration_m,
                "max_hand_cup_penetration_m": (
                    self.max_hand_cup_penetration_m
                ),
                "max_contact_penetration_limit_m": (
                    self.max_contact_penetration_m
                ),
                "upright_path": not self.upright_ever_failed,
                "hand_only_retrieval": self.non_hand_contact_steps == 0,
                "retrieval_hold_s": self.success_hold_s,
                "retrieval_success_time_s": self.retrieval_success_time_s,
                "sequence_completed": sequence_completed,
                "cup_mass_kg": self.current_mass_kg,
                "hand_cup_friction": self.current_hand_cup_friction,
                "episode_time_s": time_s,
            }
        return self._observation(metrics), float(reward), terminated, truncated, info
