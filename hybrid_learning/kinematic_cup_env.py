"""Lightweight learner-state environment and DMP-IK oracle for DAgger.

This environment models joint tracking and observation drift only.  It is
used to collect corrective labels on states visited by the learner before the
resulting policy is tested in Isaac physics.  It is not a substitute for
contact simulation and has no robot-command imports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from g1_cup_hold_isaaclab.learning.bc_dataset import (
        FEATURE_NAMES,
        PHASE_NAMES,
        compose_observation,
    )
except ModuleNotFoundError:  # CPU scripts may place the package itself on sys.path.
    from learning.bc_dataset import FEATURE_NAMES, PHASE_NAMES, compose_observation

from hybrid_control import CupConditionedCartesianDMP, DualArmIKPlanner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIOR = PROJECT_ROOT / "assets/generated/expert_reach_prior.json"
DEFAULT_URDF = PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf"
CUP_HEIGHT_M = 0.225
ACTION_HORIZON_S = 0.1


class DMPJointOraclePolicy:
    """Query the verified DMP-IK trajectory from a canonical BC observation."""

    def __init__(
        self,
        prior_path: str | Path = DEFAULT_PRIOR,
        urdf_path: str | Path = DEFAULT_URDF,
        *,
        ik_samples: int = 81,
    ) -> None:
        self.prior_path = Path(prior_path)
        self.urdf_path = Path(urdf_path)
        self.dmp = CupConditionedCartesianDMP.from_expert_prior(self.prior_path)
        self.planner = DualArmIKPlanner.from_urdf(
            self.urdf_path, expert_prior_path=self.prior_path
        )
        self.ik_samples = int(ik_samples)
        if self.ik_samples < 21:
            raise ValueError("ik_samples must be at least 21")
        self._feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
        self._cache: dict[tuple[float, float, float], Any] = {}

    def _plan(self, center: np.ndarray) -> Any:
        # Millimetre quantization keeps stable scene rows on one cached plan.
        key = tuple(float(round(value, 3)) for value in center)
        if key not in self._cache:
            cartesian = self.dmp.sample(key, samples=self.ik_samples)
            self._cache[key] = self.planner.plan(cartesian)
        return self._cache[key]

    @staticmethod
    def _sample(plan: Any, time_s: float) -> np.ndarray:
        query = float(np.clip(time_s, plan.time_s[0], plan.time_s[-1]))
        return np.asarray(
            [
                np.interp(query, plan.time_s, plan.joint_positions_rad[:, joint])
                for joint in range(14)
            ],
            dtype=np.float32,
        )

    def predict(self, observations: np.ndarray) -> np.ndarray:
        values = np.asarray(observations, dtype=np.float32)
        was_vector = values.ndim == 1
        if was_vector:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("oracle observations must follow the 61-feature contract")
        q = values[:, :14]
        center_columns = [
            self._feature_index[f"cup_center_{axis}_base_stabilized_m"]
            for axis in ("x", "y", "z")
        ]
        progress_column = self._feature_index["task_progress"]
        actions = np.empty((len(values), 14), dtype=np.float32)
        for row in range(len(values)):
            center = values[row, center_columns]
            plan = self._plan(center)
            current_time = float(values[row, progress_column]) * self.dmp.phase_times_s[-1]
            target = self._sample(plan, current_time + ACTION_HORIZON_S)
            actions[row] = target - q[row]
        actions = np.clip(actions, -0.20, 0.20)
        return actions[0] if was_vector else actions


class KinematicCupDAggerEnv:
    """Single-environment 10 Hz arm-tracking model for DAgger aggregation."""

    dt = ACTION_HORIZON_S

    def __init__(
        self,
        *,
        seed: int = 73,
        actuator_response: float = 0.82,
        process_noise_std_rad: float = 0.002,
    ) -> None:
        if not 0.0 < actuator_response <= 1.0:
            raise ValueError("actuator_response must be in (0,1]")
        self.actuator_response = float(actuator_response)
        self.process_noise_std_rad = float(process_noise_std_rad)
        self.oracle = DMPJointOraclePolicy()
        prior = json.loads(DEFAULT_PRIOR.read_text(encoding="utf-8"))
        self.boundaries = np.asarray(
            [item["time_s"] for item in prior["timeline"]], dtype=np.float64
        )
        self.stop_time = float(prior["placement_repair"]["release_start_time_s"])
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros(14, dtype=np.float32)
        self.dq = np.zeros(14, dtype=np.float32)
        self.previous_action = np.zeros(14, dtype=np.float32)
        self.center = np.asarray((0.43, 0.0275, 0.1175), dtype=np.float32)
        self.table_top = 0.005
        self.mass = 0.1547
        self.time_s = 0.0
        self._plan = None

    def _plan_sample(self, time_s: float) -> np.ndarray:
        assert self._plan is not None
        return DMPJointOraclePolicy._sample(self._plan, time_s)

    def _phase(self) -> tuple[int, float, float]:
        phase = int(
            np.clip(
                np.searchsorted(self.boundaries[1:], self.time_s, side="right"),
                0,
                len(PHASE_NAMES) - 1,
            )
        )
        progress = float(
            np.clip(
                (self.time_s - self.boundaries[phase])
                / (self.boundaries[phase + 1] - self.boundaries[phase]),
                0.0,
                1.0,
            )
        )
        task_progress = float(np.clip(self.time_s / self.boundaries[-1], 0.0, 1.0))
        return phase, progress, task_progress

    def _observation(self) -> np.ndarray:
        phase, phase_progress, task_progress = self._phase()
        lid = self.center.copy()
        lid[2] += 0.5 * CUP_HEIGHT_M
        return compose_observation(
            q_arm_rad=self.q,
            dq_arm_rad_s=self.dq,
            cup_lid_xyz_base_stabilized_m=lid,
            cup_center_xyz_base_stabilized_m=self.center,
            table_top_z_base_stabilized_m=self.table_top,
            cup_mass_kg=self.mass,
            scene_pose_observed=True,
            target_confidence=0.95,
            depth_age_s=0.03,
            depth_valid_fraction=0.90,
            phase_id=phase,
            phase_progress=phase_progress,
            task_progress=task_progress,
            previous_action=self.previous_action,
        )

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.table_top = float(self.rng.uniform(0.002, 0.008))
        self.center = np.asarray(
            (
                self.rng.uniform(0.410, 0.431),
                self.rng.uniform(0.015, 0.040),
                self.table_top + 0.5 * CUP_HEIGHT_M,
            ),
            dtype=np.float32,
        )
        self.mass = 0.1547 if self.rng.random() < 0.5 else 0.4491
        self._plan = self.oracle._plan(self.center)
        self.q = self._plan_sample(0.0) + self.rng.normal(0.0, 0.015, 14)
        self.q = self.q.astype(np.float32)
        self.dq.fill(0.0)
        self.previous_action.fill(0.0)
        self.time_s = 0.0
        return self._observation(), {"success": False}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        proposed = np.asarray(action, dtype=np.float32)
        if proposed.shape != (14,) or not np.isfinite(proposed).all():
            raise ValueError("DAgger action must be a finite 14-vector")
        executed = np.clip(proposed, -0.20, 0.20)
        old_q = self.q.copy()
        self.q = self.q + self.actuator_response * executed
        self.q += self.rng.normal(0.0, self.process_noise_std_rad, 14)
        self.q = self.q.astype(np.float32)
        self.dq = ((self.q - old_q) / self.dt).astype(np.float32)
        self.previous_action = executed
        self.time_s = min(self.time_s + self.dt, self.stop_time)
        target = self._plan_sample(self.time_s)
        error = self.q - target
        rms = float(np.sqrt(np.mean(error**2)))
        reward = float(-rms - 0.02 * np.sqrt(np.mean(executed**2)))
        terminated = self.time_s >= self.stop_time - 1.0e-9
        success = bool(rms < 0.05 and np.max(np.abs(error)) < 0.15) if terminated else False
        info = {
            "success": success,
            "terminal_reason": "complete" if success else ("tracking_error" if terminated else "running"),
            "tracking_rms_rad": rms,
        }
        return self._observation(), reward, terminated, False, info

    def close(self) -> None:
        return None


def make_kinematic_cup_env() -> KinematicCupDAggerEnv:
    return KinematicCupDAggerEnv()


def load_dmp_ik_oracle() -> DMPJointOraclePolicy:
    return DMPJointOraclePolicy()


__all__ = [
    "DMPJointOraclePolicy",
    "KinematicCupDAggerEnv",
    "load_dmp_ik_oracle",
    "make_kinematic_cup_env",
]
