"""MuJoCo replay of the Isaac G1 cup task using the same arm target plan."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from hybrid_control import AbsoluteJointTargetPlan


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf"
DEFAULT_PRIOR = PROJECT_ROOT / "assets/generated/expert_reach_prior.json"

PELVIS_WORLD_Z_M = 0.740
TABLE_TOP_WORLD_Z_M = 0.745
TABLE_SIZE_M = (0.55, 0.65, 0.028)
CUP_HEIGHT_M = 0.225
CUP_REFERENCE_CENTER_Z_M = TABLE_TOP_WORLD_Z_M + 0.5 * CUP_HEIGHT_M
CUP_SPAWN_CLEARANCE_M = 0.020


@dataclass(frozen=True)
class ActuatorParameters:
    stiffness: float
    damping: float
    armature: float
    effort_limit: float
    velocity_limit: float


def actuator_parameters(name: str) -> ActuatorParameters:
    """Mirror the four Isaac actuator groups without importing Isaac Lab."""

    if "hip_" in name or "knee" in name or "ankle_" in name:
        return ActuatorParameters(200.0, 10.0, 0.03, 140.0, 20.0)
    if name.startswith("waist_"):
        return ActuatorParameters(800.0, 20.0, 0.01, 88.0, 20.0)
    if "shoulder_" in name or "elbow" in name:
        return ActuatorParameters(400.0, 8.0, 0.01, 25.0, 20.0)
    if "wrist_" in name:
        return ActuatorParameters(80.0, 2.5, 0.005, 5.0, 15.0)
    raise ValueError(f"No actuator group for joint: {name}")


@dataclass(frozen=True)
class MujocoReplayConfig:
    """One controlled cross-engine condition."""

    plan_path: Path
    urdf_path: Path = DEFAULT_URDF
    prior_path: Path = DEFAULT_PRIOR
    cup_mass_kg: float = 0.1547
    cup_variant: str = "empty"
    table_clearance_m: float = 0.28
    cup_x_m: float = 0.430
    cup_y_m: float = 0.0275
    cup_jitter_m: float = 0.0005
    episodes: int = 1
    seed: int = 73
    timestep_s: float = 1.0 / 120.0
    actuator_strength_scale: float = 1.0
    actuator_damping_scale: float = 1.0
    friction_scale: float = 1.0
    hand_cup_friction: float | None = None
    control_delay_s: float = 0.0
    contact_time_constant_s: float = 0.020
    motion_time_scale: float = 1.0
    phase_residual_rad: tuple[float, ...] = ()
    hand_collision_model: str = "mesh"
    realtime: bool = False
    visualize: bool = False
    isaac_report_path: Path | None = None
    output_path: Path | None = None
    trace_path: Path | None = None
    export_model_path: Path | None = None

    def validate(self) -> None:
        if self.cup_mass_kg <= 0.0:
            raise ValueError("cup mass must be positive")
        if not 0.20 <= self.table_clearance_m <= 0.40:
            raise ValueError("table clearance must be in [0.20, 0.40] m")
        if not 0.0 <= self.cup_jitter_m <= 0.03:
            raise ValueError("cup jitter must be in [0, 0.03] m")
        if self.episodes < 1:
            raise ValueError("episodes must be positive")
        if not 0.001 <= self.timestep_s <= 0.02:
            raise ValueError("timestep must be in [0.001, 0.02] s")
        if self.actuator_strength_scale <= 0.0:
            raise ValueError("actuator strength scale must be positive")
        if self.actuator_damping_scale <= 0.0:
            raise ValueError("actuator damping scale must be positive")
        if self.friction_scale <= 0.0:
            raise ValueError("friction scale must be positive")
        if self.hand_cup_friction is not None and not (
            0.05 <= self.hand_cup_friction <= 3.0
        ):
            raise ValueError("hand-cup friction must be in [0.05, 3.0]")
        if not 0.0 <= self.control_delay_s <= 0.25:
            raise ValueError("control delay must be in [0, 0.25] s")
        if not 0.001 <= self.contact_time_constant_s <= 0.05:
            raise ValueError("contact time constant must be in [0.001, 0.05] s")
        if not 0.5 <= self.motion_time_scale <= 4.0:
            raise ValueError("motion time scale must be in [0.5, 4.0]")
        if self.phase_residual_rad and len(self.phase_residual_rad) != 14:
            raise ValueError("phase residual must contain exactly 14 arm joints")
        if self.phase_residual_rad and max(map(abs, self.phase_residual_rad)) > 0.08:
            raise ValueError("phase residual exceeds the +/-0.08 rad research bound")
        if self.hand_collision_model not in {
            "mesh",
            "mesh-plus-proxy",
            "proxy",
            "proxy-only",
        }:
            raise ValueError("unsupported hand collision model")
        if (
            self.hand_cup_friction is not None
            and self.hand_collision_model != "mesh"
        ):
            raise ValueError(
                "explicit hand-cup friction currently requires the measured mesh "
                "hand collision model"
            )


@dataclass(frozen=True)
class ModelBundle:
    model: mujoco.MjModel
    spec: mujoco.MjSpec
    arm_qpos_addresses: np.ndarray
    arm_dof_addresses: np.ndarray
    arm_actuator_ids: np.ndarray
    arm_effort_limits: np.ndarray
    arm_velocity_limits: np.ndarray
    cup_body_id: int
    cup_joint_id: int
    cup_qpos_address: int
    cup_dof_address: int
    cup_geom_ids: frozenset[int]
    left_hand_geom_ids: frozenset[int]
    right_hand_geom_ids: frozenset[int]
    robot_geom_ids: frozenset[int]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fixed_pelvis_urdf(urdf_path: Path) -> str:
    """Add an explicit world-to-pelvis offset before MuJoCo merges fixed links."""

    urdf_path = urdf_path.expanduser().resolve()
    root = ET.parse(urdf_path).getroot()
    for mesh in root.findall(".//mesh"):
        filename = Path(mesh.attrib["filename"])
        resolved = filename if filename.is_absolute() else urdf_path.parent / filename
        resolved = resolved.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Missing robot mesh referenced by URDF: {resolved}")
        mesh.attrib["filename"] = str(resolved)
    if root.find("link[@name='sim2sim_world']") is not None:
        raise ValueError("URDF already contains the reserved sim2sim_world link")
    root.insert(0, ET.Element("link", {"name": "sim2sim_world"}))
    joint = ET.Element(
        "joint", {"name": "sim2sim_world_to_pelvis", "type": "fixed"}
    )
    ET.SubElement(joint, "parent", {"link": "sim2sim_world"})
    ET.SubElement(joint, "child", {"link": "pelvis"})
    ET.SubElement(
        joint,
        "origin",
        {"xyz": f"0 0 {PELVIS_WORLD_Z_M:.6f}", "rpy": "0 0 0"},
    )
    root.append(joint)
    return ET.tostring(root, encoding="unicode")


def _add_robot_actuators(spec: mujoco.MjSpec, config: MujocoReplayConfig) -> None:
    for joint in tuple(spec.joints):
        name = joint.name
        parameters = actuator_parameters(name)
        joint.armature = parameters.armature
        actuator = spec.add_actuator(
            name=f"{name}_position",
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gear=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ctrllimited=1,
            ctrlrange=list(joint.range),
            forcelimited=1,
            forcerange=[
                -parameters.effort_limit * config.actuator_strength_scale,
                parameters.effort_limit * config.actuator_strength_scale,
            ],
        )
        actuator.set_to_position(
            parameters.stiffness * config.actuator_strength_scale,
            parameters.damping * config.actuator_damping_scale,
        )


def _add_cup(spec: mujoco.MjSpec, config: MujocoReplayConfig) -> None:
    mass = config.cup_mass_kg
    inertia_radius = 0.0475
    i_xy = mass * (3.0 * inertia_radius**2 + CUP_HEIGHT_M**2) / 12.0
    i_z = 0.5 * mass * inertia_radius**2
    body = spec.worldbody.add_body(
        name="cup",
        pos=[
            config.cup_x_m,
            config.cup_y_m,
            CUP_REFERENCE_CENTER_Z_M + CUP_SPAWN_CLEARANCE_M,
        ],
        mass=mass,
        ipos=[0.0, 0.0, 0.0],
        iquat=[1.0, 0.0, 0.0, 0.0],
        inertia=[i_xy, i_xy, i_z],
        explicitinertial=1,
    )
    body.add_freejoint(name="cup_free")
    sections = (
        ("cup_lower", 0.035, 0.080, -0.0725, (0.18, 0.22, 0.25, 1.0)),
        ("cup_holding_band", 0.040, 0.125, 0.0300, (0.30, 0.36, 0.40, 1.0)),
        ("cup_lid", 0.0475, 0.020, 0.1025, (0.08, 0.45, 0.70, 1.0)),
    )
    for name, radius, height, z, color in sections:
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, z],
            size=[radius, 0.5 * height, 0.0],
            mass=0.0,
            contype=2,
            conaffinity=5,
            condim=3,
            friction=[1.4 * config.friction_scale, 0.005, 0.0001],
            solref=[config.contact_time_constant_s, 1.0],
            margin=0.003,
            gap=0.003,
            rgba=color,
        )


def _add_hand_contact_proxies(
    spec: mujoco.MjSpec, config: MujocoReplayConfig
) -> None:
    """Add an engine-stable palm pad for explicit geometry ablations.

    The default ``mesh`` path does nothing.  Proxy modes are research
    ablations and are never silently substituted for the measured URDF mesh.
    """

    mode = config.hand_collision_model
    if mode == "mesh":
        return
    if mode in {"proxy", "proxy-only"}:
        for side in ("left", "right"):
            hand = spec.geom(f"{side}_hand_collision")
            hand.contype = 0
            hand.conaffinity = 0
    if mode == "proxy-only":
        for side in ("left", "right"):
            for link in ("wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link"):
                for geom in tuple(spec.body(f"{side}_{link}").geoms):
                    geom.contype = 0
                    geom.conaffinity = 0

    # The rubber-hand mesh centroid is x=0.0666 m in the fixed hand link.  The
    # hand link itself starts x=0.0415 m from wrist-yaw.  Thin boxes at the
    # inward surfaces provide matched, inspectable contact pads in both hands.
    for side, lateral in (("left", -0.040), ("right", 0.040)):
        spec.body(f"{side}_wrist_yaw_link").add_geom(
            name=f"{side}_hand_proxy",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.1081, lateral, 0.0032],
            size=[0.045, 0.006, 0.040],
            contype=1,
            conaffinity=6,
            condim=3,
            friction=[1.0 * config.friction_scale, 0.005, 0.0001],
            solref=[config.contact_time_constant_s, 1.0],
            margin=0.003,
            gap=0.003,
            rgba=[0.1, 0.8, 0.2, 0.35],
        )


def _add_world_geometry(spec: mujoco.MjSpec, config: MujocoReplayConfig) -> None:
    table_half = tuple(0.5 * value for value in TABLE_SIZE_M)
    table_center_x = config.table_clearance_m + table_half[0]
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[table_center_x, 0.0, TABLE_TOP_WORLD_Z_M - table_half[2]],
        size=table_half,
        contype=4,
        conaffinity=3,
        condim=3,
        friction=[1.0 * config.friction_scale, 0.005, 0.0001],
        solref=[config.contact_time_constant_s, 1.0],
        margin=0.003,
        gap=0.003,
        rgba=[0.42, 0.28, 0.16, 1.0],
    )
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, 0.0],
        size=[2.0, 2.0, 0.1],
        contype=4,
        conaffinity=1,
        condim=3,
        friction=[1.0 * config.friction_scale, 0.005, 0.0001],
        solref=[config.contact_time_constant_s, 1.0],
        rgba=[0.16, 0.16, 0.18, 1.0],
    )
    spec.worldbody.add_light(
        name="key_light",
        pos=[0.2, -0.8, 2.2],
        type=mujoco.mjtLightType.mjLIGHT_POINT,
        diffuse=[0.9, 0.9, 0.9],
    )


def _add_explicit_hand_cup_pairs(
    spec: mujoco.MjSpec, config: MujocoReplayConfig
) -> None:
    """Override only rubber-hand/cup friction with an auditable pair value."""

    if config.hand_cup_friction is None:
        return
    friction = [
        config.hand_cup_friction,
        config.hand_cup_friction,
        0.005,
        0.0001,
        0.0001,
    ]
    for hand in ("left_hand_collision", "right_hand_collision"):
        for cup in ("cup_lower", "cup_holding_band", "cup_lid"):
            spec.add_pair(
                name=f"{hand}__{cup}",
                geomname1=hand,
                geomname2=cup,
                condim=3,
                friction=friction,
                solref=[config.contact_time_constant_s, 1.0],
                margin=0.003,
                gap=0.003,
            )


def _named_id(model: mujoco.MjModel, object_type: Any, name: str) -> int:
    identifier = mujoco.mj_name2id(model, object_type, name)
    if identifier < 0:
        raise ValueError(f"Compiled MuJoCo model is missing {name}")
    return identifier


def build_model(config: MujocoReplayConfig, plan: AbsoluteJointTargetPlan) -> ModelBundle:
    """Build an independent MuJoCo model matching the Isaac task contract."""

    config.validate()
    spec = mujoco.MjSpec.from_string(_fixed_pelvis_urdf(config.urdf_path))
    spec.modelname = "g1_cup_sim2sim"
    spec.option.timestep = config.timestep_s
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 16
    spec.option.ls_iterations = 4

    # Category masks disable robot self-collision while allowing robot-cup,
    # robot-table, cup-table, and robot-ground contacts.  MuJoCo's URDF loader
    # marks visual-only geoms as (contype=0, conaffinity=0, group=1).  Preserve
    # that disabled state: activating them here would silently turn every
    # render mesh into collision geometry, unlike Isaac's
    # collision_from_visuals=False contract.
    for geom in tuple(spec.geoms):
        if geom.contype == 0 and geom.conaffinity == 0:
            continue
        geom.contype = 1
        geom.conaffinity = 6
        geom.condim = 3
        geom.friction = [1.0 * config.friction_scale, 0.005, 0.0001]
        geom.solref = [config.contact_time_constant_s, 1.0]

    _add_robot_actuators(spec, config)
    _add_hand_contact_proxies(spec, config)
    _add_cup(spec, config)
    _add_world_geometry(spec, config)
    _add_explicit_hand_cup_pairs(spec, config)
    model = spec.compile()
    if config.export_model_path is not None:
        destination = config.export_model_path.expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        spec.to_file(str(destination))

    arm_joint_ids = np.asarray(
        [
            _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in plan.joint_names
        ],
        dtype=np.int32,
    )
    arm_actuator_ids = np.asarray(
        [
            _named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_position")
            for name in plan.joint_names
        ],
        dtype=np.int32,
    )
    cup_body_id = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, "cup")
    cup_joint_id = _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "cup_free")
    cup_geom_ids = frozenset(
        index for index in range(model.ngeom) if model.geom_bodyid[index] == cup_body_id
    )
    left_hand_ids = {
        _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_hand_collision")
    }
    right_hand_ids = {
        _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_hand_collision")
    }
    for side, identifiers in (
        ("left", left_hand_ids),
        ("right", right_hand_ids),
    ):
        proxy = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_hand_proxy"
        )
        if proxy >= 0:
            identifiers.add(proxy)
    robot_geom_ids = frozenset(
        index
        for index in range(model.ngeom)
        if model.geom_bodyid[index] != cup_body_id
        and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index)
        not in {"table", "ground"}
    )
    return ModelBundle(
        model=model,
        spec=spec,
        arm_qpos_addresses=model.jnt_qposadr[arm_joint_ids].copy(),
        arm_dof_addresses=model.jnt_dofadr[arm_joint_ids].copy(),
        arm_actuator_ids=arm_actuator_ids,
        arm_effort_limits=np.asarray(
            [actuator_parameters(name).effort_limit for name in plan.joint_names]
        )
        * config.actuator_strength_scale,
        arm_velocity_limits=np.asarray(
            [actuator_parameters(name).velocity_limit for name in plan.joint_names]
        ),
        cup_body_id=cup_body_id,
        cup_joint_id=cup_joint_id,
        cup_qpos_address=int(model.jnt_qposadr[cup_joint_id]),
        cup_dof_address=int(model.jnt_dofadr[cup_joint_id]),
        cup_geom_ids=cup_geom_ids,
        left_hand_geom_ids=frozenset(left_hand_ids),
        right_hand_geom_ids=frozenset(right_hand_ids),
        robot_geom_ids=robot_geom_ids,
    )


def _initial_joint_position(name: str, plan: AbsoluteJointTargetPlan) -> float:
    if "hip_pitch" in name:
        return -0.10
    if "knee" in name:
        return 0.30
    if "ankle_pitch" in name:
        return -0.20
    if name in plan.joint_names:
        return float(plan.joint_targets_rad[0, plan.joint_names.index(name)])
    return 0.0


def _reset_episode(
    bundle: ModelBundle,
    plan: AbsoluteJointTargetPlan,
    cup_x: float,
    cup_y: float,
) -> mujoco.MjData:
    model = bundle.model
    data = mujoco.MjData(model)
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name == "cup_free":
            continue
        value = _initial_joint_position(name, plan)
        data.qpos[model.jnt_qposadr[joint_id]] = value
        actuator_id = _named_id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_position"
        )
        data.ctrl[actuator_id] = value
    address = bundle.cup_qpos_address
    data.qpos[address : address + 7] = (
        cup_x,
        cup_y,
        CUP_REFERENCE_CENTER_Z_M + CUP_SPAWN_CLEARANCE_M,
        1.0,
        0.0,
        0.0,
        0.0,
    )
    mujoco.mj_forward(model, data)
    return data


def _hand_contact_forces(
    bundle: ModelBundle, data: mujoco.MjData
) -> tuple[float, float, int, float, tuple[str, ...]]:
    left_force = 0.0
    right_force = 0.0
    non_hand_robot_contacts = 0
    max_penetration = 0.0
    non_hand_labels: list[str] = []
    force = np.zeros(6, dtype=np.float64)
    for index in range(data.ncon):
        contact = data.contact[index]
        pair = {int(contact.geom1), int(contact.geom2)}
        if not pair.intersection(bundle.cup_geom_ids):
            continue
        max_penetration = max(max_penetration, max(0.0, -float(contact.dist)))
        mujoco.mj_contactForce(bundle.model, data, index, force)
        normal_force = max(0.0, float(force[0]))
        if pair.intersection(bundle.left_hand_geom_ids):
            left_force += normal_force
        elif pair.intersection(bundle.right_hand_geom_ids):
            right_force += normal_force
        elif pair.intersection(bundle.robot_geom_ids):
            non_hand_robot_contacts += 1
            other = next(
                geom_id for geom_id in pair if geom_id not in bundle.cup_geom_ids
            )
            geom_name = mujoco.mj_id2name(
                bundle.model, mujoco.mjtObj.mjOBJ_GEOM, other
            )
            body_name = mujoco.mj_id2name(
                bundle.model,
                mujoco.mjtObj.mjOBJ_BODY,
                int(bundle.model.geom_bodyid[other]),
            )
            non_hand_labels.append(geom_name or f"{body_name}/collision_geom_{other}")
    return (
        left_force,
        right_force,
        non_hand_robot_contacts,
        max_penetration,
        tuple(non_hand_labels),
    )


def _episode(
    bundle: ModelBundle,
    plan: AbsoluteJointTargetPlan,
    prior: dict,
    *,
    data: mujoco.MjData,
    cup_x: float,
    cup_y: float,
    config: MujocoReplayConfig,
    viewer: Any | None,
    capture_trace: bool,
) -> tuple[dict, dict[str, np.ndarray] | None]:
    model = bundle.model
    phase_time = {
        item["phase"]: config.motion_time_scale * float(item["time_s"])
        for item in prior["timeline"]
    }
    place_time = config.motion_time_scale * float(
        prior["placement_repair"]["place_time_s"]
    )
    # Execute the complete lower/return/release action sequence.  Success is
    # determined at retrieval time; final cup pose and uprightness are not
    # success requirements after release.
    episode_duration = phase_time["release"]
    residual = np.asarray(
        config.phase_residual_rad or (0.0,) * len(plan.joint_names),
        dtype=np.float64,
    )
    reference_position = np.asarray(
        (cup_x, cup_y, CUP_REFERENCE_CENTER_Z_M), dtype=np.float64
    )

    bilateral_once = False
    lifted_once = False
    success_hold_s = 0.0
    success = False
    max_lift = -np.inf
    max_left_force = 0.0
    max_right_force = 0.0
    max_cup_penetration = 0.0
    non_hand_robot_contact_steps = 0
    retrieval_gate_non_hand_contact_steps = 0
    non_hand_contact_pair_counts: Counter[str] = Counter()
    target_error_squared = 0.0
    target_error_count = 0
    maximum_tracking_error = 0.0
    maximum_arm_velocity = np.zeros(14, dtype=np.float64)
    maximum_arm_effort = np.zeros(14, dtype=np.float64)
    actuator_saturated_steps = 0
    actuator_samples = 0
    first_bilateral_time_s: float | None = None
    first_lift_10cm_time_s: float | None = None
    first_upright_failure_time_s: float | None = None
    first_retrieval_upright_failure_time_s: float | None = None
    first_non_hand_contact_time_s: float | None = None
    first_below_table_time_s: float | None = None
    retrieval_success_time_s: float | None = None
    retrieval_non_hand_contact_steps: int | None = None
    final_values: dict[str, float | bool] = {}
    trace: dict[str, list] | None = (
        {
            "time_s": [],
            "target_q_rad": [],
            "actual_q_rad": [],
            "cup_xyz_m": [],
            "cup_quat_wxyz": [],
            "left_contact_force_n": [],
            "right_contact_force_n": [],
            "upright": [],
        }
        if capture_trace
        else None
    )

    while data.time < episode_duration:
        started = time.perf_counter()
        command_time = max(0.0, data.time - config.control_delay_s) / config.motion_time_scale
        target = plan.sample(command_time)
        contact_plan_time = phase_time["contact"] / config.motion_time_scale
        hold_plan_time = phase_time["bilateral_hold"] / config.motion_time_scale
        lower_plan_time = phase_time["lower_start"] / config.motion_time_scale
        place_plan_time = place_time / config.motion_time_scale
        if command_time <= contact_plan_time:
            residual_blend = 0.0
        elif command_time < hold_plan_time:
            fraction = (command_time - contact_plan_time) / (
                hold_plan_time - contact_plan_time
            )
            residual_blend = fraction * fraction * (3.0 - 2.0 * fraction)
        elif command_time <= lower_plan_time:
            residual_blend = 1.0
        elif command_time < place_plan_time:
            fraction = (command_time - lower_plan_time) / (
                place_plan_time - lower_plan_time
            )
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            residual_blend = 1.0 - smooth
        else:
            residual_blend = 0.0
        target = target + residual_blend * residual
        data.ctrl[bundle.arm_actuator_ids] = target
        mujoco.mj_step(model, data)

        actual = data.qpos[bundle.arm_qpos_addresses].copy()
        error = actual - target
        target_error_squared += float(np.square(error).sum())
        target_error_count += len(error)
        maximum_tracking_error = max(maximum_tracking_error, float(np.max(np.abs(error))))
        velocity = np.abs(data.qvel[bundle.arm_dof_addresses])
        maximum_arm_velocity = np.maximum(maximum_arm_velocity, velocity)
        effort = np.abs(data.actuator_force[bundle.arm_actuator_ids])
        maximum_arm_effort = np.maximum(maximum_arm_effort, effort)
        actuator_saturated_steps += int(
            np.count_nonzero(effort >= 0.99 * bundle.arm_effort_limits)
        )
        actuator_samples += len(effort)

        left_force, right_force, non_hand_contacts, penetration, non_hand_labels = (
            _hand_contact_forces(bundle, data)
        )
        max_left_force = max(max_left_force, left_force)
        max_right_force = max(max_right_force, right_force)
        max_cup_penetration = max(max_cup_penetration, penetration)
        non_hand_robot_contact_steps += int(non_hand_contacts > 0)
        if data.time < phase_time["lower_start"]:
            retrieval_gate_non_hand_contact_steps += int(non_hand_contacts > 0)
        non_hand_contact_pair_counts.update(non_hand_labels)
        if non_hand_contacts > 0 and first_non_hand_contact_time_s is None:
            first_non_hand_contact_time_s = float(data.time)
        bilateral = left_force > 1.0 and right_force > 1.0
        if bilateral and first_bilateral_time_s is None:
            first_bilateral_time_s = float(data.time)
        if phase_time["bilateral_hold"] <= data.time < phase_time["release"]:
            bilateral_once |= bilateral

        cup_position = data.xpos[bundle.cup_body_id].copy()
        lift = float(cup_position[2] - CUP_REFERENCE_CENTER_Z_M)
        max_lift = max(max_lift, lift)
        if lift >= 0.10 and first_lift_10cm_time_s is None:
            first_lift_10cm_time_s = float(data.time)
        if phase_time["lift_start"] <= data.time < phase_time["lower_start"]:
            lifted_once |= lift >= 0.10 and bilateral
        cup_rotation = data.xmat[bundle.cup_body_id].reshape(3, 3)
        upright = float(cup_rotation[2, 2])
        if upright < 0.85 and first_upright_failure_time_s is None:
            first_upright_failure_time_s = float(data.time)
        if (
            upright < 0.85
            and not success
            and data.time < phase_time["lower_start"]
            and first_retrieval_upright_failure_time_s is None
        ):
            first_retrieval_upright_failure_time_s = float(data.time)
        if cup_position[2] < TABLE_TOP_WORLD_Z_M and first_below_table_time_s is None:
            first_below_table_time_s = float(data.time)
        cup_speed = float(
            np.linalg.norm(data.qvel[bundle.cup_dof_address : bundle.cup_dof_address + 3])
        )
        placement_error = float(np.linalg.norm(cup_position - reference_position))
        retrieval_hold = (
            data.time >= phase_time["lift_start"]
            and data.time < phase_time["lower_start"]
            and lift >= 0.10
            and retrieval_gate_non_hand_contact_steps == 0
            and first_retrieval_upright_failure_time_s is None
            and upright > 0.85
            and cup_speed < 0.25
            and bilateral
        )
        if not success:
            success_hold_s = (
                success_hold_s + model.opt.timestep if retrieval_hold else 0.0
            )
            if success_hold_s >= 0.30:
                success = True
                retrieval_success_time_s = float(data.time)
                retrieval_non_hand_contact_steps = (
                    retrieval_gate_non_hand_contact_steps
                )
        final_values = {
            "final_x_error_m": abs(float(cup_position[0] - reference_position[0])),
            "final_y_error_m": abs(float(cup_position[1] - reference_position[1])),
            "final_z_error_m": abs(float(cup_position[2] - reference_position[2])),
            "final_placement_error_m": placement_error,
            "final_upright": upright,
            "final_cup_speed_m_s": cup_speed,
            "final_bilateral_contact": bilateral,
        }

        if trace is not None:
            trace["time_s"].append(data.time)
            trace["target_q_rad"].append(target.copy())
            trace["actual_q_rad"].append(actual)
            trace["cup_xyz_m"].append(cup_position)
            trace["cup_quat_wxyz"].append(data.xquat[bundle.cup_body_id].copy())
            trace["left_contact_force_n"].append(left_force)
            trace["right_contact_force_n"].append(right_force)
            trace["upright"].append(upright)
        if viewer is not None:
            if not viewer.is_running():
                raise KeyboardInterrupt
            viewer.sync()
        if config.realtime or viewer is not None:
            time.sleep(max(0.0, model.opt.timestep - (time.perf_counter() - started)))
    sequence_completed = bool(data.time >= episode_duration - model.opt.timestep)
    success = bool(success and sequence_completed)
    if retrieval_non_hand_contact_steps is None:
        retrieval_non_hand_contact_steps = retrieval_gate_non_hand_contact_steps
    result = {
        "success": success,
        "cup_start_xyz_m": reference_position.tolist(),
        "cup_spawn_xy_m": [cup_x, cup_y],
        "bilateral_once": bilateral_once,
        "lifted_once": lifted_once,
        "max_lift_m": max_lift,
        "max_left_hand_contact_force_n": max_left_force,
        "max_right_hand_contact_force_n": max_right_force,
        "max_cup_contact_penetration_m": max_cup_penetration,
        "non_hand_robot_contact_steps": non_hand_robot_contact_steps,
        "hand_only_contact_path": non_hand_robot_contact_steps == 0,
        "upright_path": first_upright_failure_time_s is None,
        "hand_only_retrieval": retrieval_non_hand_contact_steps == 0,
        "upright_to_retrieval": (
            first_retrieval_upright_failure_time_s is None
        ),
        "retrieval_hold_s": success_hold_s,
        "retrieval_success_time_s": retrieval_success_time_s,
        "retrieval_non_hand_contact_steps": retrieval_non_hand_contact_steps,
        "sequence_completed": sequence_completed,
        "episode_end_time_s": float(data.time),
        "non_hand_contact_pair_counts": dict(
            non_hand_contact_pair_counts.most_common()
        ),
        "first_bilateral_time_s": first_bilateral_time_s,
        "first_lift_10cm_time_s": first_lift_10cm_time_s,
        "first_upright_failure_time_s": first_upright_failure_time_s,
        "first_retrieval_upright_failure_time_s": (
            first_retrieval_upright_failure_time_s
        ),
        "first_non_hand_contact_time_s": first_non_hand_contact_time_s,
        "first_below_table_time_s": first_below_table_time_s,
        "arm_tracking_rms_rad": (
            target_error_squared / max(target_error_count, 1)
        )
        ** 0.5,
        "arm_tracking_max_rad": maximum_tracking_error,
        "max_arm_velocity_rad_s": float(maximum_arm_velocity.max()),
        "max_arm_velocity_fraction": float(
            np.max(maximum_arm_velocity / bundle.arm_velocity_limits)
        ),
        "max_arm_effort_nm": float(maximum_arm_effort.max()),
        "actuator_saturated_fraction": actuator_saturated_steps
        / max(actuator_samples, 1),
        **final_values,
    }
    trace_arrays = (
        {name: np.asarray(values) for name, values in trace.items()}
        if trace is not None
        else None
    )
    return result, trace_arrays


def _write_json(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_replay(config: MujocoReplayConfig) -> dict:
    """Run one MuJoCo condition and return its auditable aggregate report."""

    config.validate()
    plan_path = config.plan_path.expanduser().resolve()
    urdf_path = config.urdf_path.expanduser().resolve()
    prior_path = config.prior_path.expanduser().resolve()
    plan = AbsoluteJointTargetPlan.load(plan_path)
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    bundle = build_model(config, plan)
    rng = np.random.default_rng(config.seed)
    episodes: list[dict] = []
    first_trace = None
    for episode_index in range(config.episodes):
        jitter = rng.uniform(-config.cup_jitter_m, config.cup_jitter_m, size=2)
        cup_x = config.cup_x_m + float(jitter[0])
        cup_y = config.cup_y_m + float(jitter[1])
        data = _reset_episode(bundle, plan, cup_x, cup_y)
        if config.visualize:
            from mujoco import viewer as mujoco_viewer

            with mujoco_viewer.launch_passive(bundle.model, data) as active_viewer:
                active_viewer.cam.lookat[:] = (0.42, 0.02, 0.88)
                active_viewer.cam.distance = 1.55
                active_viewer.cam.azimuth = 132.0
                active_viewer.cam.elevation = -18.0
                result, trace = _episode(
                    bundle,
                    plan,
                    prior,
                    data=data,
                    cup_x=cup_x,
                    cup_y=cup_y,
                    config=config,
                    viewer=active_viewer,
                    capture_trace=episode_index == 0 and config.trace_path is not None,
                )
        else:
            result, trace = _episode(
                bundle,
                plan,
                prior,
                data=data,
                cup_x=cup_x,
                cup_y=cup_y,
                config=config,
                viewer=None,
                capture_trace=episode_index == 0 and config.trace_path is not None,
            )
        result["episode"] = episode_index
        episodes.append(result)
        if trace is not None:
            first_trace = trace
        print(
            f"mujoco episode={episode_index + 1}/{config.episodes} "
            f"success={int(result['success'])} "
            f"bilateral={int(result['bilateral_once'])} "
            f"max_lift_m={result['max_lift_m']:.4f} "
            f"tracking_rms_rad={result['arm_tracking_rms_rad']:.4f}"
        )

    successes = sum(int(item["success"]) for item in episodes)
    metric_names = (
        "max_lift_m",
        "max_left_hand_contact_force_n",
        "max_right_hand_contact_force_n",
        "max_cup_contact_penetration_m",
        "arm_tracking_rms_rad",
        "arm_tracking_max_rad",
        "max_arm_velocity_rad_s",
        "max_arm_velocity_fraction",
        "max_arm_effort_nm",
        "actuator_saturated_fraction",
        "final_placement_error_m",
        "final_upright",
    )
    aggregate = {
        f"mean_{name}": float(np.mean([item[name] for item in episodes]))
        for name in metric_names
    }
    report: dict[str, Any] = {
        "schema_version": "g1-mujoco-sim2sim-report-v1",
        "engine": "MuJoCo",
        "mujoco_version": mujoco.__version__,
        "method": (
            "dmp-ik-bounded-phase-residual"
            if any(abs(value) > 0.0 for value in config.phase_residual_rad)
            else "dmp-ik-absolute-plan-replay"
        ),
        "action_contract": "absolute_arm_joint_position_target_rad",
        "plan": str(plan_path),
        "plan_sha256": _sha256(plan_path),
        "urdf": str(urdf_path),
        "urdf_sha256": _sha256(urdf_path),
        "episodes": len(episodes),
        "successes": successes,
        "success_rate": successes / max(len(episodes), 1),
        "condition": {
            "cup_variant": config.cup_variant,
            "cup_mass_kg": config.cup_mass_kg,
            "table_clearance_m": config.table_clearance_m,
            "cup_x_m": config.cup_x_m,
            "cup_y_m": config.cup_y_m,
            "cup_jitter_m": config.cup_jitter_m,
            "friction_scale": config.friction_scale,
            "hand_cup_friction": config.hand_cup_friction,
            "actuator_strength_scale": config.actuator_strength_scale,
            "actuator_damping_scale": config.actuator_damping_scale,
            "control_delay_s": config.control_delay_s,
            "contact_time_constant_s": config.contact_time_constant_s,
            "motion_time_scale": config.motion_time_scale,
            "phase_residual_rad": list(
                config.phase_residual_rad or (0.0,) * len(plan.joint_names)
            ),
            "phase_residual_joint_order": list(plan.joint_names),
            "hand_collision_model": config.hand_collision_model,
            "timestep_s": config.timestep_s,
            "seed": config.seed,
        },
        "success_contract": {
            "objective": (
                "retrieve safely, then execute lower/return/release; final cup "
                "pose and uprightness are not required"
            ),
            "bilateral_hand_force_threshold_n": 1.0,
            "minimum_lift_m": 0.10,
            "minimum_upright": 0.85,
            "minimum_upright_throughout": 0.85,
            "maximum_retrieval_speed_m_s": 0.25,
            "maximum_non_hand_robot_contact_steps": 0,
            "required_stable_duration_s": 0.30,
            "retrieval_gate_end_phase": "lower_start",
            "required_sequence_end_phase": "release",
            "final_cup_pose_required": False,
            "final_cup_upright_required": False,
        },
        "aggregate": aggregate,
        "episode_results": episodes,
        "known_engine_differences": [
            "MuJoCo uses one sliding-friction coefficient; Isaac specifies static and dynamic values.",
            "MuJoCo contact solver parameters are not numerically identical to PhysX.",
            "Imported URDF mesh collision hull generation is engine-specific.",
            "Water is represented as rigid mass and inertia; sloshing is not modeled.",
        ],
        "deployment_approved": False,
    }
    if config.isaac_report_path is not None:
        isaac_path = config.isaac_report_path.expanduser().resolve()
        isaac = json.loads(isaac_path.read_text(encoding="utf-8"))
        isaac_rate = float(isaac["success_rate"])
        report["isaac_comparison"] = {
            "source_report": str(isaac_path),
            "isaac_successes": int(isaac["successes"]),
            "isaac_episodes": int(isaac["episodes"]),
            "isaac_success_rate": isaac_rate,
            "mujoco_success_rate": report["success_rate"],
            "mujoco_minus_isaac_percentage_points": 100.0
            * (report["success_rate"] - isaac_rate),
        }
    if first_trace is not None and config.trace_path is not None:
        trace_path = config.trace_path.expanduser()
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trace_path, **first_trace)
        report["first_episode_trace"] = str(trace_path.resolve())
    if config.output_path is not None:
        _write_json(report, config.output_path.expanduser())
    return report
