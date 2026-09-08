# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Residual PPO around a phase-aligned real G1 arm-motion prior."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import JointWrenchSensor
from isaaclab.utils.math import quat_apply

from .g1_cup_expert_env_cfg import G1CupExpertEnvCfg


class G1CupExpertEnv(DirectRLEnv):
    """Reach, hold, lift, and stably put back with balance-owned waist joints.

    The current real demonstrations contain a repeatable lowering/put-back
    segment, but no synchronized cup pose or contact measurement proving a
    clean release.  Success therefore ends while the cup is stably held on the
    table.  Releasing is intentionally left for a later, separately validated
    curriculum.
    """

    cfg: G1CupExpertEnvCfg

    TABLE_TOP_Z = 0.745
    CUP_START_Z = 0.8575
    REQUIRED_SUCCESS_STEPS = 12

    def __init__(self, cfg: G1CupExpertEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        prior = json.loads(Path(cfg.prior_path).read_text(encoding="utf-8"))
        self._joint_names = tuple(prior["controlled_joint_order"])
        if len(self._joint_names) != 14:
            raise ValueError("Expert task requires exactly 14 arm joints")
        self._joint_ids = torch.as_tensor(
            [self._robot.joint_names.index(name) for name in self._joint_names],
            device=self.device,
            dtype=torch.long,
        )
        waist_names = tuple(prior["controller_owned_joints"])
        self._waist_ids = torch.as_tensor(
            [self._robot.joint_names.index(name) for name in waist_names],
            device=self.device,
            dtype=torch.long,
        )
        self._timeline_names = tuple(item["phase"] for item in prior["timeline"])
        self._timeline_s = torch.tensor(
            [item["time_s"] for item in prior["timeline"]],
            device=self.device,
            dtype=torch.float32,
        )
        self._keyframes = torch.stack(
            [
                torch.tensor(
                    [prior["keyframes"][phase][joint] for joint in self._joint_names],
                    device=self.device,
                    dtype=torch.float32,
                )
                for phase in self._timeline_names
            ]
        )
        trajectory = prior.get("trajectory")
        if not trajectory:
            raise ValueError("Expert task requires the dense retargeted trajectory")
        self._trajectory_s = torch.tensor(
            trajectory["time_s"], device=self.device, dtype=torch.float32
        )
        self._trajectory_q = torch.tensor(
            trajectory["q_arm14_rad"], device=self.device, dtype=torch.float32
        )
        if self._trajectory_q.shape != (len(self._trajectory_s), 14):
            raise ValueError("Dense expert trajectory must have shape (samples, 14)")
        self._phase_time = {
            name: float(time)
            for name, time in zip(
                self._timeline_names, self._timeline_s.cpu().tolist(), strict=True
            )
        }
        placement_repair = prior.get("placement_repair", {})
        if "place_time_s" not in placement_repair:
            raise ValueError("Expert prior must declare placement_repair.place_time_s")
        self._place_time_s = float(placement_repair["place_time_s"])
        self._left_hand_id = self._robot.find_bodies("left_rubber_hand")[0][0]
        self._right_hand_id = self._robot.find_bodies("right_rubber_hand")[0][0]
        self._left_wrench_id = self._joint_wrench_sensor.body_names.index(
            "left_rubber_hand"
        )
        self._right_wrench_id = self._joint_wrench_sensor.body_names.index(
            "right_rubber_hand"
        )
        self._left_centroid_offset = torch.tensor(
            (0.066605, -0.006609, 0.003178), device=self.device
        ).repeat(self.num_envs, 1)
        self._right_centroid_offset = torch.tensor(
            (0.066605, 0.006609, 0.003178), device=self.device
        ).repeat(self.num_envs, 1)
        self._residual_scale = torch.tensor(
            cfg.residual_scale, device=self.device, dtype=torch.float32
        )
        self._actions = torch.zeros((self.num_envs, 14), device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._baseline = torch.zeros_like(self._actions)
        self._targets = self._robot.data.default_joint_pos.torch.clone()
        self._cup_start_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self._table_edge = torch.zeros(self.num_envs, device=self.device)
        self._success_steps = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._episode_success = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._bilateral_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._lifted_once = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self._max_lift = torch.zeros(self.num_envs, device=self.device)

    def _setup_scene(self) -> None:
        self._robot = Articulation(self.cfg.robot)
        self._cup = RigidObject(self.cfg.cup)
        self._table = RigidObject(self.cfg.table)
        self._joint_wrench_sensor = JointWrenchSensor(self.cfg.joint_wrench_sensor)
        self.scene.articulations["robot"] = self._robot
        self.scene.rigid_objects["cup"] = self._cup
        self.scene.rigid_objects["table"] = self._table
        self.scene.sensors["joint_wrench"] = self._joint_wrench_sensor
        sim_utils.spawn_ground_plane("/World/Ground", sim_utils.GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/Ground"])
        light = sim_utils.DomeLightCfg(
            intensity=1800.0, color=(0.80, 0.82, 0.86)
        )
        light.func("/World/Light", light)

    def _elapsed_s(self) -> torch.Tensor:
        return self.episode_length_buf.to(torch.float32) * self.step_dt

    def _motion_prior(self) -> torch.Tensor:
        elapsed = self._elapsed_s()
        upper = torch.searchsorted(self._trajectory_s, elapsed, right=True)
        upper = upper.clamp(1, len(self._trajectory_s) - 1)
        lower = upper - 1
        start_s = self._trajectory_s[lower]
        end_s = self._trajectory_s[upper]
        fraction = ((elapsed - start_s) / (end_s - start_s)).clamp(0.0, 1.0)
        return self._trajectory_q[lower] + fraction.unsqueeze(-1) * (
            self._trajectory_q[upper] - self._trajectory_q[lower]
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._previous_actions.copy_(self._actions)
        self._actions = actions.clamp(-1.0, 1.0)
        self._baseline = self._motion_prior()
        desired = self._baseline + self._residual_scale * self._actions
        lower = self._robot.data.soft_joint_pos_limits.torch[:, self._joint_ids, 0]
        upper = self._robot.data.soft_joint_pos_limits.torch[:, self._joint_ids, 1]
        desired = torch.maximum(torch.minimum(desired, upper), lower)
        self._targets[:, self._joint_ids] = desired
        self._targets[:, self._waist_ids] = 0.0

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target_index(target=self._targets)

    def _cup_pos(self) -> torch.Tensor:
        return self._cup.data.root_pos_w.torch - self.scene.env_origins

    def _hand_centers(self) -> tuple[torch.Tensor, torch.Tensor]:
        left_pos = self._robot.data.body_pos_w.torch[:, self._left_hand_id]
        left_quat = self._robot.data.body_quat_w.torch[:, self._left_hand_id]
        right_pos = self._robot.data.body_pos_w.torch[:, self._right_hand_id]
        right_quat = self._robot.data.body_quat_w.torch[:, self._right_hand_id]
        left = (
            left_pos
            + quat_apply(left_quat, self._left_centroid_offset)
            - self.scene.env_origins
        )
        right = (
            right_pos
            + quat_apply(right_quat, self._right_centroid_offset)
            - self.scene.env_origins
        )
        return left, right

    def _contact_forces(self) -> tuple[torch.Tensor, torch.Tensor]:
        force = self._joint_wrench_sensor.data.force.torch
        left, right = self._hand_centers()
        cup = self._cup_pos()
        # The fixed-joint wrench is only a load proxy, so restrict it to the cup
        # envelope.  A table collision far from the cup cannot then masquerade
        # as a bilateral hold.
        left_near_cup = torch.linalg.vector_norm(left - cup, dim=-1) < 0.105
        right_near_cup = torch.linalg.vector_norm(right - cup, dim=-1) < 0.105
        return (
            force[:, self._left_wrench_id, 1].abs() * left_near_cup,
            force[:, self._right_wrench_id, 1].abs() * right_near_cup,
        )

    def _actuator_load_proxies(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fixed-joint lateral loads for telemetry, never contact truth."""
        force = self._joint_wrench_sensor.data.force.torch
        return (
            force[:, self._left_wrench_id, 1].abs(),
            force[:, self._right_wrench_id, 1].abs(),
        )

    def _upright_score(self) -> torch.Tensor:
        local_z = torch.zeros((self.num_envs, 3), device=self.device)
        local_z[:, 2] = 1.0
        world_z = quat_apply(self._cup.data.root_quat_w.torch, local_z)
        return world_z[:, 2].clamp(-1.0, 1.0)

    def _intermediates(self) -> dict[str, torch.Tensor]:
        cup = self._cup_pos()
        left, right = self._hand_centers()
        left_force, right_force = self._contact_forces()
        return {
            "cup": cup,
            "left": left,
            "right": right,
            "left_relative": left - cup,
            "right_relative": right - cup,
            "left_force": left_force,
            "right_force": right_force,
            "lift": cup[:, 2] - self._cup_start_pos[:, 2],
            "upright": self._upright_score(),
        }

    def _get_observations(self) -> dict[str, torch.Tensor]:
        values = self._intermediates()
        forces = torch.stack(
            (values["left_force"], values["right_force"]), dim=-1
        ) / 25.0
        phase = (
            self._elapsed_s() / max(self._phase_time["release"], 1.0)
        ).clamp(0.0, 1.2).unsqueeze(-1)
        observations = torch.cat(
            (
                self._robot.data.joint_pos.torch[:, self._joint_ids],
                self._robot.data.joint_vel.torch[:, self._joint_ids] * 0.1,
                self._robot.data.joint_pos.torch[:, self._waist_ids],
                self._robot.data.joint_vel.torch[:, self._waist_ids] * 0.1,
                values["cup"],
                self._cup.data.root_quat_w.torch,
                self._cup.data.root_lin_vel_w.torch * 0.2,
                self._cup.data.root_ang_vel_w.torch * 0.2,
                values["left_relative"],
                values["right_relative"],
                forces.clamp(0.0, 4.0),
                ((self._table_edge - 0.28) / 0.03).unsqueeze(-1),
                phase,
                self._actions,
            ),
            dim=-1,
        )
        return {"policy": observations}

    def _get_rewards(self) -> torch.Tensor:
        values = self._intermediates()
        elapsed = self._elapsed_s()
        # Mesh-centroid offsets observed during the stable nominal bilateral
        # hold.  The old symmetric +/-58 mm target over-squeezed the cup and
        # encouraged PPO to trade uprightness for proximity reward.
        left_target = torch.tensor((0.002, 0.069, 0.012), device=self.device)
        right_target = torch.tensor((0.004, -0.065, 0.014), device=self.device)
        hand_error = torch.linalg.vector_norm(
            values["left_relative"] - left_target, dim=-1
        ) + torch.linalg.vector_norm(values["right_relative"] - right_target, dim=-1)
        proximity = torch.exp(-12.0 * hand_error)

        left_contact = values["left_force"] > 1.0
        right_contact = values["right_force"] > 1.0
        bilateral = left_contact & right_contact
        contact_score = 0.5 * left_contact.float() + 0.5 * right_contact.float()
        contact_phase = elapsed >= self._phase_time["contact"]
        alignment_phase = elapsed >= 2.2
        hold_phase = elapsed >= self._phase_time["bilateral_hold"]
        lift_phase = elapsed >= self._phase_time["lift_start"]
        lowering_phase = elapsed >= self._phase_time["lower_start"]
        release_phase = elapsed >= self._phase_time["release"]
        putback_phase = elapsed >= self._place_time_s
        pre_putback_phase = ~putback_phase

        lift_score = (values["lift"] / 0.16).clamp(0.0, 1.0)
        placement_error = torch.linalg.vector_norm(
            values["cup"] - self._cup_start_pos, dim=-1
        )
        placement = torch.exp(-60.0 * placement_error)
        upright = ((values["upright"] + 1.0) * 0.5).clamp(0.0, 1.0)
        upright_quality = torch.exp(-10.0 * (1.0 - values["upright"]).clamp_min(0.0))
        cup_speed = torch.linalg.vector_norm(
            self._cup.data.root_lin_vel_w.torch, dim=-1
        )
        speed_quality = torch.exp(-5.0 * cup_speed)
        q_error = self._robot.data.joint_pos.torch[:, self._joint_ids] - self._baseline
        tracking = torch.exp(-4.0 * torch.square(q_error).mean(dim=-1))
        action_rate = torch.square(self._actions - self._previous_actions).mean(dim=-1)
        residual_cost = torch.square(self._actions).mean(dim=-1)
        overload = (
            torch.relu(values["left_force"] - 16.0).square()
            + torch.relu(values["right_force"] - 16.0).square()
        ) / 128.0
        premature_contact = bilateral & ~contact_phase
        active_contact_phase = contact_phase & ~release_phase
        self._bilateral_once |= bilateral & hold_phase & ~release_phase
        self._lifted_once |= (
            (values["lift"] >= 0.10) & bilateral & lift_phase & ~lowering_phase
        )

        self._max_lift = torch.maximum(self._max_lift, values["lift"])
        putback_hold = (
            putback_phase
            & self._bilateral_once
            & self._lifted_once
            & (self._max_lift >= 0.10)
            & (placement_error < 0.015)
            & (values["upright"] > 0.85)
            & (cup_speed < 0.15)
            & bilateral
        )
        putback_quality = (
            placement
            * upright_quality
            * speed_quality
            * bilateral.float()
            * putback_phase.float()
        )
        self._success_steps = torch.where(
            putback_hold,
            self._success_steps + 1,
            torch.zeros_like(self._success_steps),
        )
        success = self._success_steps >= self.REQUIRED_SUCCESS_STEPS
        self._episode_success |= success
        dropped = self._dropped(values)
        time_limit = self.episode_length_buf >= self.max_episode_length - 1
        timeout_failure = time_limit & ~success & ~dropped
        alignment_active = alignment_phase & pre_putback_phase

        return (
            - 1.20 * (1.0 - tracking)
            + 0.45 * (proximity - 1.0) * alignment_active.float()
            + 0.50
            * (contact_score - 1.0)
            * active_contact_phase.float()
            * pre_putback_phase.float()
            + 1.30
            * (bilateral.float() - 1.0)
            * hold_phase.float()
            * pre_putback_phase.float()
            + 2.20
            * (lift_score - 1.0)
            * lift_phase.float()
            * (~lowering_phase).float()
            + 2.50
            * (placement - 1.0)
            * lowering_phase.float()
            * pre_putback_phase.float()
            - 1.25 * (1.0 - upright)
            - 1.25
            * (1.0 - upright_quality)
            * hold_phase.float()
            * pre_putback_phase.float()
            + 5.00 * (putback_quality - 1.0) * putback_phase.float()
            + 100.00 * success.float()
            - 0.75 * residual_cost
            - 0.10 * action_rate
            - 0.20 * overload
            - 0.15 * cup_speed
            - 1.00 * premature_contact.float()
            - 50.00 * dropped.float()
            - 100.00 * timeout_failure.float()
        )

    def _dropped(self, values: dict[str, torch.Tensor]) -> torch.Tensor:
        cup = values["cup"]
        return (
            (cup[:, 2] < 0.77)
            | (cup[:, 0] < 0.15)
            | (cup[:, 0] > 0.75)
            | (cup[:, 1].abs() > 0.36)
            | (values["upright"] < 0.20)
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        values = self._intermediates()
        time_limit = self.episode_length_buf >= self.max_episode_length - 1
        terminated = (
            (self._success_steps >= self.REQUIRED_SUCCESS_STEPS)
            | self._dropped(values)
            | time_limit
        )
        truncated = torch.zeros_like(terminated)
        return terminated, truncated

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)
        log = self.extras.setdefault("log", {})
        final_values = self._intermediates()
        log["Metrics/success_rate"] = self._episode_success[env_ids].float().mean().item()
        log["Metrics/max_lift_m"] = self._max_lift[env_ids].mean().item()
        log["Metrics/bilateral_once_rate"] = (
            self._bilateral_once[env_ids].float().mean().item()
        )
        log["Metrics/lifted_once_rate"] = (
            self._lifted_once[env_ids].float().mean().item()
        )
        log["Metrics/final_upright"] = final_values["upright"][env_ids].mean().item()
        log["Metrics/final_x_error_m"] = (
            final_values["cup"][env_ids, 0] - self._cup_start_pos[env_ids, 0]
        ).abs().mean().item()
        log["Metrics/final_y_error_m"] = (
            final_values["cup"][env_ids, 1] - self._cup_start_pos[env_ids, 1]
        ).abs().mean().item()
        log["Metrics/final_z_error_m"] = (
            final_values["cup"][env_ids, 2] - self._cup_start_pos[env_ids, 2]
        ).abs().mean().item()

        self._robot.reset(env_ids)
        self._cup.reset(env_ids)
        self._table.reset(env_ids)
        super()._reset_idx(env_ids)
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._success_steps[env_ids] = 0
        self._episode_success[env_ids] = False
        self._bilateral_once[env_ids] = False
        self._lifted_once[env_ids] = False
        self._max_lift[env_ids] = 0.0

        joint_pos = self._robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        self._targets[env_ids] = joint_pos
        self._robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        count = len(env_ids)
        edge = self.cfg.table_near_edge_min_m + (
            self.cfg.table_near_edge_max_m - self.cfg.table_near_edge_min_m
        ) * torch.rand(count, device=self.device)
        self._table_edge[env_ids] = edge

        table_pose = self._table.data.default_root_pose.torch[env_ids].clone()
        table_pose[:, :3] += self.scene.env_origins[env_ids]
        table_pose[:, 0] = (
            self.scene.env_origins[env_ids, 0]
            + edge
            + self.cfg.table_half_length_m
        )
        table_velocity = torch.zeros((count, 6), device=self.device)
        self._table.write_root_pose_to_sim_index(root_pose=table_pose, env_ids=env_ids)
        self._table.write_root_velocity_to_sim_index(
            root_velocity=table_velocity, env_ids=env_ids
        )

        cup_pose = self._cup.data.default_root_pose.torch[env_ids].clone()
        cup_pose[:, :3] += self.scene.env_origins[env_ids]
        jitter = self.cfg.cup_xy_jitter_m * (
            2.0 * torch.rand((count, 2), device=self.device) - 1.0
        )
        local_x = edge + self.cfg.cup_from_table_near_edge_m + jitter[:, 0]
        local_y = self.cfg.cup_lateral_y_m + jitter[:, 1]
        cup_pose[:, 0] = self.scene.env_origins[env_ids, 0] + local_x
        cup_pose[:, 1] = self.scene.env_origins[env_ids, 1] + local_y
        cup_pose[:, 2] += self.cfg.cup_spawn_clearance_m
        cup_velocity = torch.zeros((count, 6), device=self.device)
        self._cup.write_root_pose_to_sim_index(root_pose=cup_pose, env_ids=env_ids)
        self._cup.write_root_velocity_to_sim_index(
            root_velocity=cup_velocity, env_ids=env_ids
        )
        self._cup_start_pos[env_ids, 0] = local_x
        self._cup_start_pos[env_ids, 1] = local_y
        self._cup_start_pos[env_ids, 2] = self.CUP_START_Z
