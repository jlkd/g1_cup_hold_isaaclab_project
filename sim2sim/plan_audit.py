"""Kinematic and command-rate audit for an absolute G1 arm plan."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from hybrid_control import AbsoluteJointTargetPlan


# These are the controller-side limits used by G1CupExpertEnvCfg.  They are
# intentionally more conservative than several velocity fields in the source
# URDF and make the offline gate match the Isaac evaluation contract.
ISAAC_ARM_VELOCITY_LIMIT_RAD_S = {
    "left_shoulder_pitch_joint": 20.0,
    "left_shoulder_roll_joint": 20.0,
    "left_shoulder_yaw_joint": 20.0,
    "left_elbow_joint": 20.0,
    "left_wrist_roll_joint": 15.0,
    "left_wrist_pitch_joint": 15.0,
    "left_wrist_yaw_joint": 15.0,
    "right_shoulder_pitch_joint": 20.0,
    "right_shoulder_roll_joint": 20.0,
    "right_shoulder_yaw_joint": 20.0,
    "right_elbow_joint": 20.0,
    "right_wrist_roll_joint": 15.0,
    "right_wrist_pitch_joint": 15.0,
    "right_wrist_yaw_joint": 15.0,
}


@dataclass(frozen=True)
class AuditThresholds:
    """Explicit gates; acceleration is reported unless a limit is supplied."""

    max_joint_step_rad: float = 0.35
    max_velocity_fraction: float = 1.0
    max_acceleration_rad_s2: float | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _urdf_joint_limits(urdf_path: Path) -> dict[str, tuple[float, float, float, float]]:
    root = ET.parse(urdf_path).getroot()
    limits: dict[str, tuple[float, float, float, float]] = {}
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if joint.attrib.get("type") != "revolute" or limit is None:
            continue
        limits[joint.attrib["name"]] = (
            float(limit.attrib["lower"]),
            float(limit.attrib["upper"]),
            float(limit.attrib.get("velocity", "inf")),
            float(limit.attrib.get("effort", "inf")),
        )
    return limits


def audit_plan(
    plan_path: str | Path,
    urdf_path: str | Path,
    *,
    thresholds: AuditThresholds | None = None,
) -> dict:
    """Return a machine-readable command audit without running a simulator."""

    plan_path = Path(plan_path).expanduser().resolve()
    urdf_path = Path(urdf_path).expanduser().resolve()
    thresholds = thresholds or AuditThresholds()
    plan = AbsoluteJointTargetPlan.load(plan_path)
    limits = _urdf_joint_limits(urdf_path)

    dt = np.diff(plan.time_s)
    step = np.diff(plan.joint_targets_rad.astype(np.float64), axis=0)
    segment_velocity = step / dt[:, None]
    if len(segment_velocity) > 1:
        velocity_dt = 0.5 * (dt[:-1] + dt[1:])
        segment_acceleration = np.diff(segment_velocity, axis=0) / velocity_dt[:, None]
    else:
        segment_acceleration = np.zeros((0, len(plan.joint_names)))

    per_joint: dict[str, dict[str, float | bool]] = {}
    violations: list[str] = []
    for index, name in enumerate(plan.joint_names):
        if name not in limits:
            violations.append(f"{name}: missing from URDF")
            continue
        lower, upper, urdf_velocity, effort = limits[name]
        q = plan.joint_targets_rad[:, index].astype(np.float64)
        max_velocity = float(np.max(np.abs(segment_velocity[:, index])))
        max_acceleration = (
            float(np.max(np.abs(segment_acceleration[:, index])))
            if len(segment_acceleration)
            else 0.0
        )
        controller_velocity = ISAAC_ARM_VELOCITY_LIMIT_RAD_S[name]
        minimum_margin = float(min(np.min(q - lower), np.min(upper - q)))
        maximum_step = float(np.max(np.abs(step[:, index])))
        within_position = minimum_margin >= -1.0e-7
        within_velocity = (
            max_velocity
            <= thresholds.max_velocity_fraction * controller_velocity + 1.0e-9
        )
        within_step = maximum_step <= thresholds.max_joint_step_rad + 1.0e-9
        within_acceleration = (
            thresholds.max_acceleration_rad_s2 is None
            or max_acceleration <= thresholds.max_acceleration_rad_s2 + 1.0e-9
        )
        if not within_position:
            violations.append(f"{name}: target exceeds URDF position limit")
        if not within_velocity:
            violations.append(f"{name}: target velocity exceeds controller limit")
        if not within_step:
            violations.append(f"{name}: adjacent target step exceeds gate")
        if not within_acceleration:
            violations.append(f"{name}: target acceleration exceeds gate")
        per_joint[name] = {
            "minimum_position_margin_rad": minimum_margin,
            "maximum_adjacent_step_rad": maximum_step,
            "maximum_target_velocity_rad_s": max_velocity,
            "maximum_target_acceleration_rad_s2": max_acceleration,
            "controller_velocity_limit_rad_s": controller_velocity,
            "urdf_velocity_limit_rad_s": urdf_velocity,
            "urdf_effort_limit_nm": effort,
            "within_position_limit": within_position,
            "within_velocity_gate": within_velocity,
            "within_step_gate": within_step,
            "within_acceleration_gate": within_acceleration,
        }

    global_max_step_index = np.unravel_index(np.argmax(np.abs(step)), step.shape)
    global_max_velocity_index = np.unravel_index(
        np.argmax(np.abs(segment_velocity)), segment_velocity.shape
    )
    global_max_acceleration = (
        float(np.max(np.abs(segment_acceleration))) if len(segment_acceleration) else 0.0
    )
    return {
        "schema_version": "g1-plan-dynamics-audit-v1",
        "plan": str(plan_path),
        "plan_sha256": _sha256(plan_path),
        "urdf": str(urdf_path),
        "urdf_sha256": _sha256(urdf_path),
        "samples": len(plan.time_s),
        "duration_s": plan.duration_s,
        "sample_interval_s": {
            "minimum": float(np.min(dt)),
            "median": float(np.median(dt)),
            "maximum": float(np.max(dt)),
        },
        "global": {
            "maximum_adjacent_step_rad": float(np.max(np.abs(step))),
            "maximum_step_joint": plan.joint_names[global_max_step_index[1]],
            "maximum_step_time_s": float(plan.time_s[global_max_step_index[0]]),
            "maximum_target_velocity_rad_s": float(
                np.max(np.abs(segment_velocity))
            ),
            "maximum_velocity_joint": plan.joint_names[global_max_velocity_index[1]],
            "maximum_velocity_time_s": float(
                plan.time_s[global_max_velocity_index[0]]
            ),
            "maximum_target_acceleration_rad_s2": global_max_acceleration,
            "minimum_position_margin_rad": min(
                float(values["minimum_position_margin_rad"])
                for values in per_joint.values()
            ),
        },
        "thresholds": {
            "max_joint_step_rad": thresholds.max_joint_step_rad,
            "max_velocity_fraction": thresholds.max_velocity_fraction,
            "max_acceleration_rad_s2": thresholds.max_acceleration_rad_s2,
        },
        "per_joint": per_joint,
        "violations": violations,
        "kinematic_gate_pass": not violations,
        "torque_gate_evaluated": False,
        "note": (
            "Target acceleration is piecewise-linear knot acceleration. "
            "Torque/contact safety is evaluated by the physics replay, not this audit."
        ),
        "deployment_approved": False,
    }


def write_report(report: dict, output: str | Path) -> Path:
    destination = Path(output).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination
