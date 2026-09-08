#!/usr/bin/env python3
"""Prepare the episode-disjoint 61x14 behavior-cloning dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_ROOT = (
    PROJECT_ROOT / "source/g1_cup_hold_isaaclab/g1_cup_hold_isaaclab"
)
sys.path.insert(0, str(MODULE_ROOT))

from learning.bc_dataset import (  # noqa: E402
    HistoricScene,
    build_demo_dataset,
    load_bc_dataset,
    merge_compatible_datasets,
    write_bc_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expert-export",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/expert_dataset_v2",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/bc_dataset_v1",
    )
    parser.add_argument(
        "--trajectory-class",
        action="append",
        dest="trajectory_classes",
        default=None,
        help="repeat to include more classes (default: nominal_success only)",
    )
    parser.add_argument("--sample-rate", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--cup-lid-x", type=float, default=0.478)
    parser.add_argument("--cup-lid-y", type=float, default=0.030)
    parser.add_argument("--cup-lid-z", type=float, default=0.230)
    parser.add_argument("--cup-height", type=float, default=0.225)
    parser.add_argument("--table-top-z", type=float, default=0.005)
    parser.add_argument(
        "--append-dataset",
        type=Path,
        action="append",
        default=[],
        help="append oracle/DAgger rows that already use the exact 61x14 contract",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    scene = HistoricScene(
        cup_lid_xyz_m=(args.cup_lid_x, args.cup_lid_y, args.cup_lid_z),
        cup_height_m=args.cup_height,
        table_top_z_m=args.table_top_z,
    )
    data, metadata = build_demo_dataset(
        args.expert_export,
        trajectory_classes=tuple(args.trajectory_classes or ("nominal_success",)),
        scene=scene,
        rate_hz=args.sample_rate,
        seed=args.seed,
    )
    if args.append_dataset:
        appended = [load_bc_dataset(path) for path in args.append_dataset]
        data = merge_compatible_datasets([data, *appended])
        metadata["appended_datasets"] = [
            str(path.expanduser().resolve()) for path in args.append_dataset
        ]
        metadata["observation_count"] = int(data["observations"].shape[0])
    output = write_bc_dataset(
        args.output, data, metadata, overwrite=args.force
    )
    print(json.dumps(metadata["split_counts"], indent=2))
    print(f"Wrote BC dataset: {output}")


if __name__ == "__main__":
    main()
