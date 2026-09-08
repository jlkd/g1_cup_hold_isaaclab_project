#!/usr/bin/env python3
"""Build scene-conditioned BC rows from the expert DMP and verified IK.

The demonstrations define the motion shape.  DMP retargeting and fixed-waist
IK create labels for reachable RGB-D/YOLO scene poses.  Small joint-state and
perception perturbations train corrective rather than purely open-loop
actions.  Historical real rows may be merged at a lower weight.

This script is offline and publishes no robot commands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "source/g1_cup_hold_isaaclab"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT))

from g1_cup_hold_isaaclab.learning.bc_dataset import (  # noqa: E402
    ACTION_NAMES,
    FEATURE_NAMES,
    PHASE_NAMES,
    SCHEMA_VERSION,
    SPLIT_NAMES,
    compose_observation,
    load_bc_dataset,
    merge_compatible_datasets,
    validate_bc_dataset,
    write_bc_dataset,
)
from hybrid_control import (  # noqa: E402
    CupConditionedCartesianDMP,
    DualArmIKPlanner,
    IKUnreachableError,
)


CUP_HEIGHT_M = 0.225
MASS_OPTIONS_KG = (0.1547, 0.4491)


def _sample_joint_plan(plan: Any, query_time_s: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            np.interp(query_time_s, plan.time_s, plan.joint_positions_rad[:, joint])
            for joint in range(14)
        ],
        axis=1,
    )


def _phase_coordinates(
    time_s: np.ndarray, boundaries_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase = np.searchsorted(boundaries_s[1:], time_s, side="right")
    phase = np.clip(phase, 0, len(PHASE_NAMES) - 1).astype(np.int16)
    start = boundaries_s[phase]
    stop = boundaries_s[phase + 1]
    progress = np.clip((time_s - start) / (stop - start), 0.0, 1.0)
    task_progress = np.clip(time_s / boundaries_s[-1], 0.0, 1.0)
    return phase, progress.astype(np.float32), task_progress.astype(np.float32)


def _balanced_weights(phase: np.ndarray, split: np.ndarray) -> np.ndarray:
    counts = np.bincount(phase[split == 0], minlength=len(PHASE_NAMES)).astype(float)
    if np.any(counts == 0):
        raise ValueError("training scenes do not cover every phase")
    inverse = counts.sum() / (len(PHASE_NAMES) * counts)
    weights = inverse[phase].astype(np.float32)
    weights /= weights[split == 0].mean()
    return weights


def _scene_split(scene_index: int, scene_count: int, rng: np.random.Generator) -> int:
    # The caller creates one random permutation before invoking this function.
    validation_count = max(1, round(0.15 * scene_count))
    test_count = max(1, round(0.15 * scene_count))
    if scene_index < test_count:
        return 2
    if scene_index < test_count + validation_count:
        return 1
    return 0


def build_dataset(args: argparse.Namespace) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    prior_payload = json.loads(args.prior.read_text(encoding="utf-8"))
    boundaries = np.asarray(
        [item["time_s"] for item in prior_payload["timeline"]], dtype=np.float64
    )
    stop_time = float(prior_payload["placement_repair"]["release_start_time_s"])
    row_times = np.arange(0.0, stop_time - args.action_horizon + 1.0e-9, 1.0 / args.rate_hz)
    target_times = row_times + args.action_horizon
    phase, phase_progress, task_progress = _phase_coordinates(row_times, boundaries)
    dmp = CupConditionedCartesianDMP.from_expert_prior(args.prior)
    planner = DualArmIKPlanner.from_urdf(
        args.urdf, expert_prior_path=args.prior
    )
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(args.scenes)
    split_for_scene = np.empty(args.scenes, dtype=np.int8)
    for rank, scene_index in enumerate(order):
        split_for_scene[scene_index] = _scene_split(rank, args.scenes, rng)

    observation_chunks: list[np.ndarray] = []
    action_chunks: list[np.ndarray] = []
    phase_chunks: list[np.ndarray] = []
    split_chunks: list[np.ndarray] = []
    episode_chunks: list[np.ndarray] = []
    source_chunks: list[np.ndarray] = []
    scene_manifest: list[dict[str, Any]] = []
    rejected = 0
    attempts = 0
    while len(scene_manifest) < args.scenes:
        attempts += 1
        if attempts > args.scenes * 20:
            raise RuntimeError("could not sample enough reachable scenes")
        cup_x = float(rng.uniform(args.cup_x_min, args.cup_x_max))
        cup_y = float(rng.uniform(args.cup_y_min, args.cup_y_max))
        table_top = float(rng.uniform(args.table_top_min, args.table_top_max))
        cup_center = np.asarray((cup_x, cup_y, table_top + 0.5 * CUP_HEIGHT_M))
        cartesian = dmp.sample(cup_center, samples=args.ik_samples)
        try:
            plan = planner.plan(
                cartesian,
                position_abort_threshold_m=args.max_hand_error,
            )
        except IKUnreachableError:
            rejected += 1
            continue

        scene_index = len(scene_manifest)
        q_nominal = _sample_joint_plan(plan, row_times)
        q_future = _sample_joint_plan(plan, target_times)
        dq_nominal = np.gradient(q_nominal, row_times, axis=0, edge_order=2)
        count = len(row_times)

        # Corrective BC: observations are slightly displaced from the oracle
        # trajectory, while labels point 100 ms ahead on the verified plan.
        q_noise = rng.normal(0.0, args.joint_noise_std, q_nominal.shape)
        q_observed = q_nominal + q_noise
        dq_observed = dq_nominal + rng.normal(
            0.0, args.velocity_noise_std, dq_nominal.shape
        )
        actions = q_future - q_observed
        previous = np.zeros_like(actions)
        previous[1:] = actions[:-1]

        mass = float(MASS_OPTIONS_KG[scene_index % len(MASS_OPTIONS_KG)])
        fixed_bias = rng.normal(0.0, args.pose_bias_std, 3)
        lid_true = cup_center.copy()
        lid_true[2] += 0.5 * CUP_HEIGHT_M
        observations = np.stack(
            [
                compose_observation(
                    q_arm_rad=q_observed[row],
                    dq_arm_rad_s=dq_observed[row],
                    cup_lid_xyz_base_stabilized_m=(
                        lid_true
                        + fixed_bias
                        + rng.normal(0.0, args.pose_jitter_std, 3)
                    ),
                    cup_center_xyz_base_stabilized_m=(
                        cup_center
                        + fixed_bias
                        + rng.normal(0.0, args.pose_jitter_std, 3)
                    ),
                    table_top_z_base_stabilized_m=table_top,
                    cup_mass_kg=mass,
                    scene_pose_observed=True,
                    target_confidence=float(rng.uniform(0.80, 1.0)),
                    depth_age_s=float(rng.uniform(0.0, 0.10)),
                    depth_valid_fraction=float(rng.uniform(0.70, 1.0)),
                    phase_id=int(phase[row]),
                    phase_progress=float(phase_progress[row]),
                    task_progress=float(task_progress[row]),
                    previous_action=previous[row],
                )
                for row in range(count)
            ]
        ).astype(np.float32)

        split_value = int(split_for_scene[scene_index])
        observation_chunks.append(observations)
        action_chunks.append(actions.astype(np.float32))
        phase_chunks.append(phase.copy())
        split_chunks.append(np.full(count, split_value, dtype=np.int8))
        episode_chunks.append(np.full(count, scene_index, dtype=np.int32))
        source_chunks.append(np.full(count, "dmp_ik_oracle"))
        scene_manifest.append(
            {
                "scene_id": scene_index,
                "split": SPLIT_NAMES[split_value],
                "cup_center_base_stabilized_m": cup_center.tolist(),
                "table_top_z_base_stabilized_m": table_top,
                "cup_mass_kg": mass,
                "ik_max_hand_error_m": plan.report.max_position_error_m,
                "samples": count,
            }
        )
        if len(scene_manifest) % 10 == 0:
            print(
                f"planned scenes={len(scene_manifest)}/{args.scenes} "
                f"rejected={rejected}",
                flush=True,
            )

    oracle: dict[str, np.ndarray] = {
        "schema_version": np.asarray([SCHEMA_VERSION], dtype=np.int32),
        "observations": np.concatenate(observation_chunks),
        "actions": np.concatenate(action_chunks),
        "phase_id": np.concatenate(phase_chunks),
        "split": np.concatenate(split_chunks),
        "episode_id": np.concatenate(episode_chunks),
        "feature_names": np.asarray(FEATURE_NAMES),
        "action_names": np.asarray(ACTION_NAMES),
        "phase_names": np.asarray(PHASE_NAMES),
        "split_names": np.asarray(SPLIT_NAMES),
        "source_kind": np.concatenate(source_chunks),
    }
    oracle["sample_weights"] = _balanced_weights(
        oracle["phase_id"], oracle["split"]
    )
    validate_bc_dataset(oracle)

    sources = [oracle]
    source_counts = {"dmp_ik_oracle": int(len(oracle["actions"]))}
    if args.real_demo_dataset is not None:
        real = load_bc_dataset(args.real_demo_dataset)
        real = dict(real)
        real["sample_weights"] = (
            np.asarray(real["sample_weights"], dtype=np.float32) * args.real_demo_weight
        )
        # Avoid numeric episode collisions in merged audit data.
        real["episode_id"] = np.asarray(real["episode_id"], dtype=np.int64) + args.scenes
        sources.append(real)
        source_counts["real_demo"] = int(len(real["actions"]))
    merged = merge_compatible_datasets(sources)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": "cup_conditioned_dmp_fixed_waist_ik_oracle",
        "source_expert_prior": str(args.prior.resolve()),
        "source_real_demo_dataset": (
            str(args.real_demo_dataset.resolve())
            if args.real_demo_dataset is not None
            else None
        ),
        "source_counts": source_counts,
        "real_demo_weight": args.real_demo_weight,
        "scene_count": args.scenes,
        "scene_split_is_disjoint": True,
        "scene_manifest": scene_manifest,
        "rejected_unreachable_scene_samples": rejected,
        "row_rate_hz": args.rate_hz,
        "action_horizon_s": args.action_horizon,
        "action_semantics": "q_verified_plan(t+0.1)-q_observed(t)",
        "cup_x_sampling_m": [args.cup_x_min, args.cup_x_max],
        "cup_y_sampling_m": [args.cup_y_min, args.cup_y_max],
        "table_top_sampling_m": [args.table_top_min, args.table_top_max],
        "masses_kg": list(MASS_OPTIONS_KG),
        "noise": {
            "joint_std_rad": args.joint_noise_std,
            "joint_velocity_std_rad_s": args.velocity_noise_std,
            "scene_fixed_bias_std_m": args.pose_bias_std,
            "scene_row_jitter_std_m": args.pose_jitter_std,
        },
        "observation_count": int(len(merged["actions"])),
        "observation_dimension": len(FEATURE_NAMES),
        "action_dimension": len(ACTION_NAMES),
        "limitations": [
            "Oracle scenes use simulator geometry, not synchronized real demonstrations.",
            "The current RGB-D detector supplies a cup point, not full 6-DoF pose.",
            "Offline prediction accuracy is not physical task success.",
        ],
        "robot_command_capable": False,
        "deployment_approved": False,
    }
    return merged, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prior",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/expert_reach_prior.json",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf",
    )
    parser.add_argument(
        "--real-demo-dataset",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/bc_dataset_v1",
    )
    parser.add_argument("--real-demo-weight", type=float, default=0.25)
    parser.add_argument("--scenes", type=int, default=72)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--action-horizon", type=float, default=0.1)
    parser.add_argument("--ik-samples", type=int, default=81)
    parser.add_argument("--max-hand-error", type=float, default=0.010)
    parser.add_argument("--cup-x-min", type=float, default=0.410)
    parser.add_argument("--cup-x-max", type=float, default=0.433)
    parser.add_argument("--cup-y-min", type=float, default=0.015)
    parser.add_argument("--cup-y-max", type=float, default=0.040)
    parser.add_argument("--table-top-min", type=float, default=0.002)
    parser.add_argument("--table-top-max", type=float, default=0.008)
    parser.add_argument("--joint-noise-std", type=float, default=0.015)
    parser.add_argument("--velocity-noise-std", type=float, default=0.05)
    parser.add_argument("--pose-bias-std", type=float, default=0.003)
    parser.add_argument("--pose-jitter-std", type=float, default=0.001)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/bc_scene_conditioned_v1",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.scenes < 12 or args.ik_samples < 21:
        parser.error("--scenes must be >=12 and --ik-samples >=21")
    if not 0.0 < args.action_horizon <= 0.25:
        parser.error("--action-horizon must be in (0,0.25]")
    if min(args.rate_hz, args.max_hand_error) <= 0.0:
        parser.error("rate and error threshold must be positive")
    if not 0.0 <= args.real_demo_weight <= 1.0:
        parser.error("--real-demo-weight must be in [0,1]")
    return args


def main() -> None:
    args = parse_args()
    data, metadata = build_dataset(args)
    output = write_bc_dataset(
        args.output, data, metadata, overwrite=args.force
    )
    print(f"Wrote scene-conditioned BC dataset: {output}")
    print(json.dumps(metadata["source_counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
