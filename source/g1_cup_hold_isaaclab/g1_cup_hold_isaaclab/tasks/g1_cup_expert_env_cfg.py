# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for demonstration-prior G1 reach, hold, lift, and put-back."""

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
CUP_EMPTY_URDF = PROJECT_ROOT / "assets/generated/measured_cup_empty.urdf"
EXPERT_PRIOR_PATH = PROJECT_ROOT / "assets/generated/expert_reach_prior.json"


def _load_prior() -> dict:
    return json.loads(EXPERT_PRIOR_PATH.read_text(encoding="utf-8"))


def _approach_pose() -> dict[str, float]:
    return _load_prior()["keyframes"]["approach"]


def _episode_length() -> float:
    # This curriculum ends at stable put-back.  Stop before the synthetic hand
    # opening begins so an unvalidated release cannot contaminate its reward.
    return float(_load_prior()["placement_repair"]["release_start_time_s"])


@configclass
class G1CupExpertEnvCfg(DirectRLEnvCfg):
    """Fixed-pelvis, balance-compatible 14-arm residual task."""

    decimation = 2
    episode_length_s = _episode_length()
    action_space = 14
    observation_space = 71
    state_space = 0
    is_finite_horizon = False

    prior_path = str(EXPERT_PRIOR_PATH)
    table_near_edge_min_m = 0.25
    table_near_edge_max_m = 0.31
    cup_from_table_near_edge_m = 0.15
    cup_lateral_y_m = 0.0275
    cup_xy_jitter_m = 0.005
    cup_spawn_clearance_m = 0.020
    table_half_length_m = 0.275
    residual_scale = (
        0.04,
        0.04,
        0.04,
        0.05,
        0.05,
        0.06,
        0.06,
        0.04,
        0.04,
        0.04,
        0.05,
        0.05,
        0.06,
        0.06,
    )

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
                "waist_.*_joint": 0.0,
                **_approach_pose(),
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
            asset_path=str(CUP_EMPTY_URDF),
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
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.003, rest_offset=0.0
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.6,
                dynamic_friction=1.4,
                restitution=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.430, 0.0275, 0.8575),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.55, 0.65, 0.028),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, disable_gravity=True
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.003, rest_offset=0.0
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.2,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.42, 0.28, 0.16)
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.555, 0.0, 0.731),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    joint_wrench_sensor: JointWrenchSensorCfg = JointWrenchSensorCfg(
        prim_path="/World/envs/env_.*/Robot",
        update_period=0.0,
    )
