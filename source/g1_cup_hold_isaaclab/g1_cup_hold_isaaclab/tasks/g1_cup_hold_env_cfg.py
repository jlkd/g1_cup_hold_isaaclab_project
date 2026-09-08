# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for fixed-pelvis G1 bilateral cup holding."""

from __future__ import annotations

import json
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import JointWrenchSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass


PROJECT_ROOT = Path(__file__).resolve().parents[4]
G1_URDF = PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf"
CUP_URDF = PROJECT_ROOT / "assets/generated/measured_cup.urdf"
PRIOR_PATH = PROJECT_ROOT / "assets/generated/hold_prior.json"


def _load_approach_pose() -> dict[str, float]:
    """Load the generated upper-body approach keyframe [rad]."""
    payload = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    return payload["keyframes"]["approach"]


@configclass
class G1CupHoldEnvCfg(DirectRLEnvCfg):
    """Direct-RL task for two static G1 hands holding one measured cup."""

    decimation = 2
    episode_length_s = 5.0
    action_space = 17
    observation_space = 73
    state_space = 0
    is_finite_horizon = False

    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.2,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=2.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(G1_URDF),
            fix_base=True,
            merge_fixed_joints=False,
            collision_from_visuals=False,
            collision_type="Convex Hull",
            self_collision=False,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
            ),
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0,
                    damping=0.0,
                ),
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.740),
            rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos={
                ".*_hip_pitch_joint": -0.10,
                ".*_knee_joint": 0.30,
                ".*_ankle_pitch_joint": -0.20,
                **_load_approach_pose(),
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[
                    ".*_hip_.*_joint",
                    ".*_knee_joint",
                    ".*_ankle_.*_joint",
                ],
                effort_limit_sim=140.0,
                velocity_limit_sim=20.0,
                stiffness=200.0,
                damping=10.0,
                armature=0.03,
            ),
            "waist": ImplicitActuatorCfg(
                joint_names_expr=["waist_.*_joint"],
                effort_limit_sim=88.0,
                velocity_limit_sim=20.0,
                stiffness=800.0,
                damping=20.0,
                armature=0.01,
            ),
            "shoulders_elbows": ImplicitActuatorCfg(
                joint_names_expr=[".*_shoulder_.*_joint", ".*_elbow_joint"],
                effort_limit_sim=25.0,
                velocity_limit_sim=20.0,
                stiffness=400.0,
                damping=8.0,
                armature=0.01,
            ),
            "wrists": ImplicitActuatorCfg(
                joint_names_expr=[".*_wrist_.*_joint"],
                effort_limit_sim=5.0,
                velocity_limit_sim=15.0,
                stiffness=80.0,
                damping=2.5,
                armature=0.005,
            ),
        },
    )

    cup: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Cup",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(CUP_URDF),
            fix_base=False,
            merge_fixed_joints=False,
            collision_from_visuals=False,
            collision_type="Convex Hull",
            joint_drive=None,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.003, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.6,
                dynamic_friction=1.4,
                restitution=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.500, -0.095, 0.8575),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    joint_wrench_sensor: JointWrenchSensorCfg = JointWrenchSensorCfg(
        prim_path="/World/envs/env_.*/Robot",
        update_period=0.0,
    )

    table = sim_utils.CuboidCfg(
        size=(0.55, 0.65, 0.028),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.003, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.2,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.28, 0.16)),
    )
