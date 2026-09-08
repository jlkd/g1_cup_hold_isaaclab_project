#!/usr/bin/env python3
"""Fit a collision-aware 14-arm simulation prior to the real G1 demonstrations.

The real recordings provide joint motion but no synchronized cup pose.  We
therefore preserve their *relative Cartesian hand motion* and anchor the
``lift_start`` hand centers around the measured cup in simulation.  Waist
joints are fixed at zero so the resulting prior matches the intended balanced
stand plus 14-arm deployment contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf"
DEFAULT_EXPERT = (
    PROJECT_ROOT / "assets/generated/expert_dataset_v2/expert_motion_prior.npz"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "assets/generated/expert_reach_prior.json"

RAW_PHASES = (
    "approach",
    "contact",
    "bilateral_hold",
    "lift_start",
    "lift_apex",
    "release",
)
CANONICAL_PHASES = (
    "approach",
    "contact",
    "bilateral_hold",
    "lift_start",
    "lower_start",
    "release",
)
ARM_JOINTS = (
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
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
HAND_CENTROID = {
    "left": np.array((0.066605, -0.006609, 0.003178)),
    "right": np.array((0.066605, 0.006609, 0.003178)),
}


def _configuration(
    model: pin.Model,
    arm_ids: np.ndarray,
    arm_values: np.ndarray,
    waist_ids: np.ndarray,
    waist_values: np.ndarray,
) -> np.ndarray:
    q = pin.neutral(model)
    for side in ("left", "right"):
        for suffix, value in (
            ("hip_pitch_joint", -0.10),
            ("knee_joint", 0.30),
            ("ankle_pitch_joint", -0.20),
        ):
            joint = model.getJointId(f"{side}_{suffix}")
            q[model.joints[joint].idx_q] = value
    q[waist_ids] = waist_values
    q[arm_ids] = arm_values
    return q


def _hand_poses(
    model: pin.Model,
    data: pin.Data,
    q: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result = {}
    for side in ("left", "right"):
        pose = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
        center = pose.translation + pose.rotation @ HAND_CENTROID[side]
        result[side] = (center.copy(), pose.rotation.copy())
    return result


def _solve_phase(
    model: pin.Model,
    arm_ids: np.ndarray,
    waist_ids: np.ndarray,
    initial: np.ndarray,
    reference: np.ndarray,
    desired: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, dict[str, float]]:
    data = model.createData()
    waist = np.zeros(3, dtype=np.float64)
    lower = model.lowerPositionLimit[arm_ids]
    upper = model.upperPositionLimit[arm_ids]

    def residual(arm: np.ndarray) -> np.ndarray:
        poses = _hand_poses(
            model,
            data,
            _configuration(model, arm_ids, arm, waist_ids, waist),
        )
        values: list[float] = []
        for side in ("left", "right"):
            center, rotation = poses[side]
            desired_center, desired_rotation = desired[side]
            values.extend(35.0 * (center - desired_center))
            values.extend(0.12 * pin.log3(desired_rotation.T @ rotation))
        values.extend(0.025 * (arm - reference))
        return np.asarray(values)

    solution = least_squares(
        residual,
        np.clip(initial, lower + 1.0e-5, upper - 1.0e-5),
        bounds=(lower, upper),
        max_nfev=6000,
        ftol=1.0e-12,
        xtol=1.0e-12,
        gtol=1.0e-12,
    ).x
    solved = _hand_poses(
        model,
        data,
        _configuration(model, arm_ids, solution, waist_ids, waist),
    )
    metrics = {
        f"{side}_position_error_m": float(
            np.linalg.norm(solved[side][0] - desired[side][0])
        )
        for side in ("left", "right")
    }
    return solution, metrics


def build_prior(
    urdf: Path,
    expert_path: Path,
    *,
    cup_center_from_pelvis: np.ndarray,
    holding_lateral_offset: float,
    holding_vertical_offset: float,
    time_scale: float,
) -> dict:
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    arm_ids = np.asarray(
        [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINTS]
    )
    waist_ids = np.asarray(
        [model.joints[model.getJointId(name)].idx_q for name in WAIST_JOINTS]
    )
    with np.load(expert_path, allow_pickle=False) as expert:
        phases = tuple(expert["raw_phase_names"].astype(str))
        if phases != RAW_PHASES:
            raise ValueError(f"Unexpected raw phase order: {phases}")
        joint_names17 = tuple(expert["nominal_joint_names17"].astype(str))
        expected17 = tuple(name.removesuffix("_joint") for name in WAIST_JOINTS + ARM_JOINTS)
        if joint_names17 != expected17:
            raise ValueError("Expert prior joint order does not match the G1 arm contract")
        phase_q17 = np.asarray(expert["nominal_phase_q17_median"], dtype=np.float64)
        segment_q17 = np.asarray(
            expert["nominal_segment_q17_median"], dtype=np.float64
        )
        segment_durations = np.asarray(
            expert["nominal_segment_duration_s_median"], dtype=np.float64
        )
        segment_knots = int(expert["segment_knots"][0])
        source_episodes = expert["nominal_source_episodes"].astype(str).tolist()
    if segment_q17.shape != (5, segment_knots, 17):
        raise ValueError(
            "Expert segment prior must contain five phase segments in the 17-joint contract"
        )

    real_poses: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for phase_index, phase in enumerate(RAW_PHASES):
        q = _configuration(
            model,
            arm_ids,
            phase_q17[phase_index, 3:],
            waist_ids,
            phase_q17[phase_index, :3],
        )
        real_poses[phase] = _hand_poses(model, data, q)

    anchor_phase = "lift_start"
    anchor_targets = {
        "left": cup_center_from_pelvis
        + np.array((0.0, holding_lateral_offset, holding_vertical_offset)),
        "right": cup_center_from_pelvis
        + np.array((0.0, -holding_lateral_offset, holding_vertical_offset)),
    }
    translation = {
        side: anchor_targets[side] - real_poses[anchor_phase][side][0]
        for side in ("left", "right")
    }

    def desired_from_row(row: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        pose = _hand_poses(
            model,
            data,
            _configuration(model, arm_ids, row[3:], waist_ids, row[:3]),
        )
        return {
            side: (pose[side][0] + translation[side], pose[side][1])
            for side in ("left", "right")
        }

    desired_by_phase = {}
    for phase_index, phase in enumerate(RAW_PHASES):
        desired_by_phase[phase] = {}
        for side in ("left", "right"):
            desired_by_phase[phase][side] = (
                real_poses[phase][side][0] + translation[side],
                real_poses[phase][side][1],
            )

    scaled_durations = segment_durations * float(time_scale)
    edge_times = np.concatenate(([0.0], np.cumsum(scaled_durations)))
    trajectory_times: list[float] = []
    trajectory_rows: list[np.ndarray] = []
    for segment_index, duration in enumerate(scaled_durations):
        for knot in range(segment_knots):
            if segment_index > 0 and knot == 0:
                continue
            fraction = knot / (segment_knots - 1)
            trajectory_times.append(float(edge_times[segment_index] + fraction * duration))
            trajectory_rows.append(segment_q17[segment_index, knot])

    trajectory_q: list[np.ndarray] = []
    trajectory_errors: list[dict[str, float]] = []
    solution = trajectory_rows[0][3:].copy()
    for row in trajectory_rows:
        solution, error = _solve_phase(
            model,
            arm_ids,
            waist_ids,
            solution,
            row[3:],
            desired_from_row(row),
        )
        trajectory_q.append(solution.copy())
        trajectory_errors.append(error)

    # The recorded arms begin below the tabletop.  Directly interpolating the
    # first phase (or using only its endpoints) can sweep a rubber hand through
    # the table when the robot is at the closest measured clearance.  Preserve
    # the demonstrated start and contact poses, but raise both hands in front
    # of the table before moving forward.  This synthesized waypoint is kept
    # explicit in the output rather than being presented as recorded data.
    contact_index = segment_knots - 1
    clear_time_s = float(edge_times[1] * 0.35)
    clear_target = {
        side: (
            np.array(
                (
                    desired_by_phase["approach"][side][0][0],
                    desired_by_phase["approach"][side][0][1],
                    0.180,
                )
            ),
            np.eye(3),
        )
        for side in ("left", "right")
    }
    clear_solution, clear_error = _solve_phase(
        model,
        arm_ids,
        waist_ids,
        trajectory_q[0],
        trajectory_rows[0][3:],
        clear_target,
    )
    start_solution = trajectory_q[0].copy()
    contact_solution = trajectory_q[contact_index].copy()
    for sample_index in range(contact_index + 1):
        sample_time = trajectory_times[sample_index]
        if sample_time <= clear_time_s:
            fraction = sample_time / clear_time_s
            trajectory_q[sample_index] = start_solution + fraction * (
                clear_solution - start_solution
            )
        else:
            fraction = (sample_time - clear_time_s) / (
                edge_times[1] - clear_time_s
            )
            trajectory_q[sample_index] = clear_solution + fraction * (
                contact_solution - clear_solution
            )

    # The recordings do not contain synchronized cup pose.  Their final arm
    # state is therefore not evidence that the cup returned to its original
    # Cartesian point; replaying it directly displaces and tips the simulated
    # cup.  Keep the demonstrated lift apex, then add an explicit symmetric
    # place-hold target followed by lateral opening at the measured start pose.
    lower_index = (segment_knots - 1) * 4
    release_index = (segment_knots - 1) * 5
    recorded_release_time_s = float(edge_times[5])
    place_time_s = float(edge_times[4] + 0.75 * scaled_durations[4])
    release_start_time_s = place_time_s + 1.0
    release_end_time_s = release_start_time_s + 1.0
    for sample_index in range(lower_index, release_index + 1):
        fraction = (sample_index - lower_index) / (release_index - lower_index)
        trajectory_times[sample_index] = float(
            edge_times[4] + fraction * (release_end_time_s - edge_times[4])
        )
    edge_times[5] = release_end_time_s
    hold_rotation = {side: np.eye(3) for side in ("left", "right")}
    placement_vertical_offset = 0.015
    place_target = {
        "left": (
            cup_center_from_pelvis
            + np.array((0.0, holding_lateral_offset, placement_vertical_offset)),
            hold_rotation["left"],
        ),
        "right": (
            cup_center_from_pelvis
            + np.array((0.0, -holding_lateral_offset, placement_vertical_offset)),
            hold_rotation["right"],
        ),
    }
    release_lateral_offset = 0.105
    release_target = {
        "left": (
            cup_center_from_pelvis
            + np.array((0.0, release_lateral_offset, placement_vertical_offset)),
            hold_rotation["left"],
        ),
        "right": (
            cup_center_from_pelvis
            + np.array((0.0, -release_lateral_offset, placement_vertical_offset)),
            hold_rotation["right"],
        ),
    }
    place_solution, place_error = _solve_phase(
        model,
        arm_ids,
        waist_ids,
        trajectory_q[lower_index],
        trajectory_rows[release_index][3:],
        place_target,
    )
    release_solution, release_error = _solve_phase(
        model,
        arm_ids,
        waist_ids,
        place_solution,
        trajectory_rows[release_index][3:],
        release_target,
    )
    desired_by_phase["release"] = release_target
    trajectory_errors[release_index] = release_error
    lower_solution = trajectory_q[lower_index].copy()
    for sample_index in range(lower_index, release_index + 1):
        sample_time = trajectory_times[sample_index]
        if sample_time <= place_time_s:
            fraction = (sample_time - edge_times[4]) / (
                place_time_s - edge_times[4]
            )
            trajectory_q[sample_index] = lower_solution + fraction * (
                place_solution - lower_solution
            )
        elif sample_time < release_start_time_s:
            trajectory_q[sample_index] = place_solution.copy()
        else:
            fraction = (sample_time - release_start_time_s) / (
                release_end_time_s - release_start_time_s
            )
            trajectory_q[sample_index] = place_solution + fraction * (
                release_solution - place_solution
            )

    boundary_indices = [0] + [
        (segment_knots - 1) * index for index in range(1, len(CANONICAL_PHASES))
    ]
    keyframes = {}
    targets = {}
    metrics = {}
    for phase_index, (raw_phase, canonical_phase, sample_index) in enumerate(
        zip(RAW_PHASES, CANONICAL_PHASES, boundary_indices, strict=True)
    ):
        solution = trajectory_q[sample_index]
        keyframes[canonical_phase] = dict(
            zip(ARM_JOINTS, map(float, solution), strict=True)
        )
        targets[canonical_phase] = {
            side: desired_by_phase[raw_phase][side][0].tolist()
            for side in ("left", "right")
        }
        metrics[canonical_phase] = trajectory_errors[sample_index]

    timeline = [
        {"phase": phase, "time_s": float(time)}
        for phase, time in zip(CANONICAL_PHASES, edge_times, strict=True)
    ]
    trajectory_q_array = np.asarray(trajectory_q, dtype=np.float64)
    return {
        "schema_version": 3,
        "kind": "phase_aligned_real_expert_cartesian_retarget",
        "controlled_joint_order": list(ARM_JOINTS),
        "controller_owned_joints": list(WAIST_JOINTS),
        "controller_owned_reference_rad": {name: 0.0 for name in WAIST_JOINTS},
        "cup_center_from_pelvis_m": cup_center_from_pelvis.tolist(),
        "table_near_edge_randomization_m": [0.25, 0.31],
        "raw_phase_mapping": dict(zip(RAW_PHASES, CANONICAL_PHASES, strict=True)),
        "anchor": {
            "phase": anchor_phase,
            "lateral_offset_m": holding_lateral_offset,
            "vertical_offset_m": holding_vertical_offset,
        },
        "time_scale": float(time_scale),
        "timeline": timeline,
        "keyframes": keyframes,
        "trajectory": {
            "sample_count": len(trajectory_times),
            "time_s": trajectory_times,
            "q_arm14_rad": trajectory_q_array.tolist(),
            "max_position_error_m": float(
                max(max(item.values()) for item in trajectory_errors)
            ),
        },
        "collision_avoidance_repair": {
            "source": "synthetic_safety_waypoint_not_recorded_demonstration",
            "applies_before_phase": "contact",
            "time_s": clear_time_s,
            "hand_center_z_from_pelvis_m": 0.180,
            "joint_position_rad": clear_solution.tolist(),
            "ik_position_error_m": clear_error,
        },
        "placement_repair": {
            "source": "synthetic_place_and_open_waypoints_no_recorded_cup_pose",
            "recorded_release_time_s": recorded_release_time_s,
            "place_time_s": place_time_s,
            "release_start_time_s": release_start_time_s,
            "release_end_time_s": release_end_time_s,
            "placement_vertical_offset_m": placement_vertical_offset,
            "place_joint_position_rad": place_solution.tolist(),
            "place_ik_position_error_m": place_error,
            "release_lateral_offset_m": release_lateral_offset,
            "release_joint_position_rad": release_solution.tolist(),
            "release_ik_position_error_m": release_error,
        },
        "desired_hand_centers_from_pelvis_m": targets,
        "metrics": metrics,
        "source_expert_prior": str(expert_path.resolve()),
        "source_episode_count": len(source_episodes),
        "source_episodes": source_episodes,
        "limitations": [
            "No synchronized real cup pose was recorded.",
            "Relative real hand motion is translated onto the measured simulation cup.",
            "Waist is fixed at zero for balanced-controller compatibility.",
            "The full 64-knot-per-segment median is retained instead of endpoint interpolation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--expert", type=Path, default=DEFAULT_EXPERT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--cup_x",
        type=float,
        default=0.430,
        help=(
            "nominal cup center from pelvis; paired with a 0.28 m table edge "
            "this assumes the cup is 0.15 m behind the near edge"
        ),
    )
    parser.add_argument("--cup_y", type=float, default=0.0275)
    parser.add_argument("--cup_z_from_pelvis", type=float, default=0.1175)
    parser.add_argument("--holding_lateral_offset", type=float, default=0.058)
    parser.add_argument("--holding_vertical_offset", type=float, default=0.0225)
    parser.add_argument(
        "--time_scale",
        type=float,
        default=1.0,
        help="multiply real median segment durations; 1.0 preserves teaching speed",
    )
    args = parser.parse_args()
    if args.time_scale <= 0.0:
        parser.error("--time_scale must be positive")
    payload = build_prior(
        args.urdf.resolve(),
        args.expert.resolve(),
        cup_center_from_pelvis=np.array(
            (args.cup_x, args.cup_y, args.cup_z_from_pelvis), dtype=np.float64
        ),
        holding_lateral_offset=args.holding_lateral_offset,
        holding_vertical_offset=args.holding_vertical_offset,
        time_scale=args.time_scale,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2))
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
