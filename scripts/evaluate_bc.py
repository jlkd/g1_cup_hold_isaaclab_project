#!/usr/bin/env python3
"""Evaluate a BC checkpoint on episode-held-out offline rows."""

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

from learning.bc_dataset import load_bc_dataset  # noqa: E402
from learning.bc_policy import (  # noqa: E402
    BCPolicy,
    evaluate_bc_policy,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/bc_dataset_v1",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "logs/bc_demo_v1/model.npz",
    )
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="test"
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    split = {"train": 0, "validation": 1, "test": 2}[args.split]
    report = evaluate_bc_policy(
        BCPolicy.load(args.model), load_bc_dataset(args.dataset), split=split
    )
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.expanduser().write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
