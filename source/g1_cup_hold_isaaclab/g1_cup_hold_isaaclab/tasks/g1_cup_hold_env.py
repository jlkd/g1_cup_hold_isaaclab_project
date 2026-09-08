# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-pelvis G1 residual-PPO environment for bilateral cup holding."""

from __future__ import annotations

import json

import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import JointWrenchSensor
from isaaclab.utils.math import quat_apply

from .g1_cup_hold_env_cfg import G1CupHoldEnvCfg, PRIOR_PATH


class G1CupHoldEnv(DirectRLEnv):
    """Learn residual upper-body control around a collision-aware holding prior."""

    cfg: G1CupHoldEnvCfg

    TABLE_TOP_Z = 0.745
    CUP_START_Z = 0.8575
    SUCCESS_LIFT = 0.022
    REQUIRED_SUCCESS_STEPS = 12
    PRECONTACT_END = 60
    SQUEEZE_END = 120
    LIFT_START = 150
    LIFT_END = 225

    def __init__(self, cfg: G1CupHoldEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        prior = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
        self._joint_names = tuple(prior["controlled_joint_order"])
        self._joint_ids = torch.as_tensor(
            [self._robot.joint_names.index(name) for name in self._joint_names],
            device=self.device,
            dtype=torch.long,
        )
        self._keyframes = {
            name: torch.tensor(
                [values[joint] for joint in self._joint_names],
                device=self.device,
                dtype=torch.float32,
            )
            for name, values in prior["keyframes"].items()
        }
        self._left_hand_id = self._robot.find_bodies("left_rubber_hand")[0][0]
        self._right_hand_id = self._robot.find_bodies("right_rubber_hand")[0][0]
        self._left_wrench_id = self._joint_wrench_sensor.body_names.index("left_rubber_hand")
        self._right_wrench_id = self._joint_wrench_sensor.body_names.index("right_rubber_hand")
        self._left_centroid_offset = torch.tensor(
            (0.066605, -0.006609, 0.003178), device=self.device
        ).repeat(self.num_envs, 1)
        self._right_centroid_offset = torch.tensor(
            (0.066605, 0.006609, 0.003178), device=self.device
        ).repeat(self.num_envs, 1)
        self._residual_scale = torch.tensor(
            (
                0.012,
                0.012,
                0.018,
                0.035,
                0.035,
                0.040,
                0.040,
                0.050,
                0.050,
                0.050,
                0.035,
                0.035,
                0.040,
                0.040,
                0.050,
                0.050,
                0.050,
            ),
            device=self.device,
        )
        self._actions = torch.zeros((self.num_envs, 17), device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._baseline = torch.zeros_like(self._actions)
        self._targets = self._robot.data.default_joint_pos.torch.clone()
        self._success_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._episode_success = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._max_lift = torch.zeros(self.num_envs, device=self.device)

    def _setup_scene(self) -> None:
        self._robot = Articulation(self.cfg.robot)
        self._cup = RigidObject(self.cfg.cup)
        self._joint_wrench_sensor = JointWrenchSensor(self.cfg.joint_wrench_sensor)
        self.scene.articulations["robot"] = self._robot
        self.scene.rigid_objects["cup"] = self._cup
        self.scene.sensors["joint_wrench"] = self._joint_wrench_sensor
        self.cfg.table.func(
            "/World/envs/env_.*/Table",
            self.cfg.table,
            translation=(0.55, 0.0, 0.731),
        )
        sim_utils.spawn_ground_plane("/World/Ground", sim_utils.GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/Ground"])
        light = sim_utils.DomeLightCfg(intensity=1800.0, color=(0.80, 0.82, 0.86))
        light.func("/World/Light", light)

    @staticmethod
    def _lerp(start: torch.Tensor, end: torch.Tensor, fraction: torch.Tensor) -> torch.Tensor:
        """Interpolate a batched fraction between two joint keyframes."""
        return start + fraction.unsqueeze(-1) * (end - start)

    def _motion_prior(self) -> torch.Tensor:
        """Return the scripted approach-squeeze-lift joint target [rad]."""
        step = self.episode_length_buf.to(torch.float32)
        phase = (step / self.PRECONTACT_END).clamp(0.0, 1.0)
        target = self._lerp(self._keyframes["approach"], self._keyframes["precontact"], phase)

        mask = step >= self.PRECONTACT_END
        phase = ((step - self.PRECONTACT_END) / (self.SQUEEZE_END - self.PRECONTACT_END)).clamp(0.0, 1.0)
        squeeze = self._lerp(self._keyframes["precontact"], self._keyframes["squeeze"], phase)
        target = torch.where(mask.unsqueeze(-1), squeeze, target)

        mask = step >= self.LIFT_START
        phase = ((step - self.LIFT_START) / (self.LIFT_END - self.LIFT_START)).clamp(0.0, 1.0)
        lift = self._lerp(self._keyframes["squeeze"], self._keyframes["lift"], phase)
        target = torch.where(mask.unsqueeze(-1), lift, target)
        return target

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._previous_actions.copy_(self._actions)
        self._actions = actions.clamp(-1.0, 1.0)
        self._baseline = self._motion_prior()
        desired = self._baseline + self._residual_scale * self._actions
        joint_lower = self._robot.data.soft_joint_pos_limits.torch[:, self._joint_ids, 0]
        joint_upper = self._robot.data.soft_joint_pos_limits.torch[:, self._joint_ids, 1]
        desired = torch.maximum(torch.minimum(desired, joint_upper), joint_lower)
        self._targets[:, self._joint_ids] = desired

    def _apply_action(self) -> None:
        self._robot.set_joint_position_target_index(target=self._targets)

    def _cup_pos(self) -> torch.Tensor:
        """Cup center relative to each replicated environment [m]."""
        return self._cup.data.root_pos_w.torch - self.scene.env_origins

    def _hand_centers(self) -> tuple[torch.Tensor, torch.Tensor]:
        left_pos = self._robot.data.body_pos_w.torch[:, self._left_hand_id]
        left_quat = self._robot.data.body_quat_w.torch[:, self._left_hand_id]
        right_pos = self._robot.data.body_pos_w.torch[:, self._right_hand_id]
        right_quat = self._robot.data.body_quat_w.torch[:, self._right_hand_id]
        left = left_pos + quat_apply(left_quat, self._left_centroid_offset) - self.scene.env_origins
        right = right_pos + quat_apply(right_quat, self._right_centroid_offset) - self.scene.env_origins
        return left, right

    def _contact_forces(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Incoming hand-joint force is used as a contact-load proxy. Taking the
        # lateral component rejects most of the hand's own gravity load.
        force = self._joint_wrench_sensor.data.force.torch
        left = force[:, self._left_wrench_id, 1].abs()
        right = force[:, self._right_wrench_id, 1].abs()
        return left, right

    def _upright_score(self) -> torch.Tensor:
        local_z = torch.zeros((self.num_envs, 3), device=self.device)
        local_z[:, 2] = 1.0
        world_z = quat_apply(self._cup.data.root_quat_w.torch, local_z)
        return world_z[:, 2].clamp(-1.0, 1.0)

    def _intermediates(self) -> dict[str, torch.Tensor]:
        cup = self._cup_pos()
        left, right = self._hand_centers()
        left_force, right_force = self._contact_forces()
        lift = cup[:, 2] - self.CUP_START_Z
        upright = self._upright_score()
        return {
            "cup": cup,
            "left": left,
            "right": right,
            "left_relative": left - cup,
            "right_relative": right - cup,
            "left_force": left_force,
            "right_force": right_force,
            "lift": lift,
            "upright": upright,
        }

    def _get_observations(self) -> dict[str, torch.Tensor]:
        values = self._intermediates()
        force_scale = torch.stack((values["left_force"], values["right_force"]), dim=-1) / 25.0
        phase = (self.episode_length_buf.to(torch.float32) / self.max_episode_length).unsqueeze(-1)
        observations = torch.cat(
            (
                self._robot.data.joint_pos.torch[:, self._joint_ids],
                self._robot.data.joint_vel.torch[:, self._joint_ids] * 0.1,
                values["cup"],
                self._cup.data.root_quat_w.torch,
                self._cup.data.root_lin_vel_w.torch * 0.2,
                self._cup.data.root_ang_vel_w.torch * 0.2,
                values["left_relative"],
                values["right_relative"],
                force_scale.clamp(0.0, 4.0),
                phase,
                self._actions,
            ),
            dim=-1,
        )
        return {"policy": observations}

    def _get_rewards(self) -> torch.Tensor:
        values = self._intermediates()
        target_left = torch.tensor((0.0, 0.069, 0.0225), device=self.device)
        target_right = torch.tensor((0.0, -0.069, 0.0225), device=self.device)
        hand_error = torch.linalg.vector_norm(values["left_relative"] - target_left, dim=-1)
        hand_error += torch.linalg.vector_norm(values["right_relative"] - target_right, dim=-1)
        proximity = torch.exp(-18.0 * hand_error)

        left_contact = values["left_force"] > 1.0
        right_contact = values["right_force"] > 1.0
        bilateral = left_contact & right_contact
        contact_score = 0.5 * left_contact.to(torch.float32) + 0.5 * right_contact.to(torch.float32)
        lift_score = (values["lift"] / 0.030).clamp(0.0, 1.0)
        upright_score = ((values["upright"] + 1.0) * 0.5).clamp(0.0, 1.0)
        cup_speed = torch.linalg.vector_norm(self._cup.data.root_lin_vel_w.torch, dim=-1)
        action_rate = torch.square(self._actions - self._previous_actions).mean(dim=-1)
        residual_cost = torch.square(self._actions).mean(dim=-1)
        below_table = (values["left"][:, 2] < self.TABLE_TOP_Z + 0.015) | (
            values["right"][:, 2] < self.TABLE_TOP_Z + 0.015
        )

        instant_success = (
            (values["lift"] >= self.SUCCESS_LIFT)
            & bilateral
            & (values["upright"] > 0.90)
            & (cup_speed < 0.25)
        )
        self._success_steps = torch.where(
            instant_success,
            self._success_steps + 1,
            (self._success_steps - 1).clamp_min(0),
        )
        success = self._success_steps >= self.REQUIRED_SUCCESS_STEPS
        self._episode_success |= success
        self._max_lift = torch.maximum(self._max_lift, values["lift"])
        dropped = self._dropped(values)
        return (
            0.50 * proximity
            + 0.60 * contact_score
            + 1.50 * bilateral.to(torch.float32)
            + 2.50 * lift_score
            + 0.30 * upright_score
            + 8.00 * success.to(torch.float32)
            - 0.08 * residual_cost
            - 0.04 * action_rate
            - 0.20 * cup_speed
            - 1.50 * below_table.to(torch.float32)
            - 4.00 * dropped.to(torch.float32)
        )

    @staticmethod
    def _dropped(values: dict[str, torch.Tensor]) -> torch.Tensor:
        cup = values["cup"]
        return (
            (cup[:, 2] < 0.78)
            | (cup[:, 0] < 0.20)
            | (cup[:, 0] > 0.90)
            | (cup[:, 1].abs() > 0.36)
            | (values["upright"] < 0.20)
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        values = self._intermediates()
        terminated = (self._success_steps >= self.REQUIRED_SUCCESS_STEPS) | self._dropped(values)
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)
        log = self.extras.setdefault("log", {})
        log["Metrics/success_rate"] = self._episode_success[env_ids].float().mean().item()
        log["Metrics/max_lift_m"] = self._max_lift[env_ids].mean().item()
        left_force, right_force = self._contact_forces()
        log["Metrics/min_hand_force_n"] = torch.minimum(left_force, right_force)[env_ids].mean().item()

        self._robot.reset(env_ids)
        self._cup.reset(env_ids)
        super()._reset_idx(env_ids)
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._success_steps[env_ids] = 0
        self._episode_success[env_ids] = False
        self._max_lift[env_ids] = 0.0

        joint_pos = self._robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        self._targets[env_ids] = joint_pos
        self._robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        cup_pose = self._cup.data.default_root_pose.torch[env_ids].clone()
        cup_pose[:, :3] += self.scene.env_origins[env_ids]
        # Millimetre-scale placement variation prevents exact-pose memorization
        # while remaining inside the scripted pre-hold capture region.
        cup_pose[:, 0:2] += 0.003 * (2.0 * torch.rand_like(cup_pose[:, 0:2]) - 1.0)
        cup_velocity = torch.zeros((len(env_ids), 6), device=self.device)
        self._cup.write_root_pose_to_sim_index(root_pose=cup_pose, env_ids=env_ids)
        self._cup.write_root_velocity_to_sim_index(root_velocity=cup_velocity, env_ids=env_ids)
