#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Solve reproducible G1 bilateral cup-holding motion-prior keyframes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf"
CONTROLLED_JOINTS = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
REFERENCE = np.array(
    (
        0.0,
        0.0,
        0.30,
        -0.036,
        -0.166,
        -0.223,
        1.317,
        -0.346,
        -0.054,
        0.159,
        -0.002,
        0.107,
        0.047,
        1.208,
        0.148,
        -0.142,
        -0.089,
    )
)
HAND_CENTROID = {
    "left": np.array((0.066605, -0.006609, 0.003178)),
    "right": np.array((0.066605, 0.006609, 0.003178)),
}


def solve_keyframe(
    model: pin.Model,
    q_base: np.ndarray,
    controlled_ids: np.ndarray,
    initial: np.ndarray,
    cup_xyz: np.ndarray,
    lateral_offset: float,
    lift: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve one bilateral hand pose around the cup.

    Args:
        model: Pinocchio G1 kinematic model.
        q_base: Full nominal joint configuration [rad].
        controlled_ids: Indices of the 17 upper-body joints.
        initial: Optimization seed [rad].
        cup_xyz: Cup center expressed from pelvis [m].
        lateral_offset: Hand-center offset from cup center [m].
        lift: Vertical hand displacement above the holding band [m].

    Returns:
        Solved joint positions [rad] and Cartesian error metrics [m].
    """
    data = model.createData()
    frames = {
        "left": model.getFrameId("left_rubber_hand"),
        "right": model.getFrameId("right_rubber_hand"),
    }
    desired_rotation = np.eye(3)
    centers = {
        "left": cup_xyz + np.array((0.0, lateral_offset, lift)),
        "right": cup_xyz + np.array((0.0, -lateral_offset, lift)),
    }
    lower = model.lowerPositionLimit[controlled_ids]
    upper = model.upperPositionLimit[controlled_ids]

    def configuration(upper_body: np.ndarray) -> np.ndarray:
        q = q_base.copy()
        q[controlled_ids] = upper_body
        return q

    def residual(upper_body: np.ndarray) -> np.ndarray:
        pin.forwardKinematics(model, data, configuration(upper_body))
        pin.updateFramePlacements(model, data)
        values: list[float] = []
        for side in ("left", "right"):
            pose = data.oMf[frames[side]]
            center = pose.translation + pose.rotation @ HAND_CENTROID[side]
            values.extend(30.0 * (center - centers[side]))
            values.extend(0.20 * pin.log3(desired_rotation.T @ pose.rotation))
        values.extend(0.02 * (upper_body - REFERENCE))
        values.extend(0.20 * upper_body[:2])
        return np.asarray(values)

    result = least_squares(
        residual,
        np.clip(initial, lower + 1.0e-5, upper - 1.0e-5),
        bounds=(lower, upper),
        max_nfev=5000,
        ftol=1.0e-12,
        xtol=1.0e-12,
        gtol=1.0e-12,
    )
    pin.forwardKinematics(model, data, configuration(result.x))
    pin.updateFramePlacements(model, data)
    errors = {}
    for side in ("left", "right"):
        pose = data.oMf[frames[side]]
        center = pose.translation + pose.rotation @ HAND_CENTROID[side]
        errors[f"{side}_position_error_m"] = float(np.linalg.norm(center - centers[side]))
    return result.x, errors


def main() -> None:
    """Solve approach, precontact, squeeze, and lift keyframes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/hold_prior.json",
    )
    args = parser.parse_args()
    model = pin.buildModelFromUrdf(str(args.urdf))
    q_base = pin.neutral(model)
    for side in ("left", "right"):
        defaults = (("hip_pitch_joint", -0.10), ("knee_joint", 0.30), ("ankle_pitch_joint", -0.20))
        for suffix, value in defaults:
            joint = model.getJointId(f"{side}_{suffix}")
            q_base[model.joints[joint].idx_q] = value
    controlled_ids = np.asarray(
        [model.joints[model.getJointId(name)].idx_q for name in CONTROLLED_JOINTS]
    )
    # Cup center relative to pelvis: world center z=0.8575 m and pelvis z=0.7400 m.
    cup_xyz = np.array((0.50, -0.095, 0.1175))
    specifications = (
        ("approach", 0.115, 0.0225),
        ("precontact", 0.082, 0.0225),
        # The target intentionally enters the conservative hand/cup collision
        # envelope. PhysX stops the rigid bodies at contact and the remaining
        # position-servo error generates bilateral holding force.
        ("squeeze", 0.058, 0.0225),
        ("lift", 0.058, 0.0525),
    )
    solution = REFERENCE.copy()
    keyframes = {}
    metrics = {}
    for name, offset, lift in specifications:
        solution, error = solve_keyframe(
            model,
            q_base,
            controlled_ids,
            solution,
            cup_xyz,
            offset,
            lift,
        )
        keyframes[name] = dict(zip(CONTROLLED_JOINTS, map(float, solution), strict=True))
        metrics[name] = error

    payload = {
        "schema_version": 1,
        "controlled_joint_order": CONTROLLED_JOINTS,
        "cup_center_from_pelvis_m": cup_xyz.tolist(),
        "keyframes": keyframes,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
