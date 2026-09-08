#!/usr/bin/env python3
"""Compare deterministic IK, behavior cloning, and BC-plus-residual policies."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "source/g1_cup_hold_isaaclab"))
sys.path.insert(
    0,
    str(
        PROJECT_ROOT
        / "source/g1_cup_hold_isaaclab/g1_cup_hold_isaaclab"
    ),
)

from hybrid_learning.comparison import compare_offline, compare_rollouts  # noqa: E402
from hybrid_learning.dagger import DAggerDataset  # noqa: E402
from hybrid_learning.policies import load_policy  # noqa: E402


def python_object(locator: str):
    module_name, attribute = locator.split(":", 1)
    value = importlib.import_module(module_name)
    for part in attribute.split("."):
        value = getattr(value, part)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ik-policy", required=True)
    parser.add_argument("--bc-policy", required=True)
    parser.add_argument("--hybrid-policy", required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--split", default=None)
    parser.add_argument("--l2-tolerance", type=float, default=0.05)
    parser.add_argument("--environment-factory")
    parser.add_argument("--seeds", default="73,137,211")
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.dataset is None) == (args.environment_factory is None):
        parser.error("choose exactly one of --dataset or --environment-factory")
    return args


def main() -> None:
    args = parse_args()
    methods = {
        "deterministic_ik": load_policy(args.ik_policy),
        "behavior_cloning": load_policy(args.bc_policy),
        "bc_plus_residual": load_policy(args.hybrid_policy),
    }
    if args.dataset is not None:
        report = compare_offline(
            DAggerDataset.load(args.dataset),
            methods,
            split=args.split,
            l2_tolerance=args.l2_tolerance,
        )
    else:
        seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
        report = compare_rollouts(
            python_object(args.environment_factory),
            methods,
            seeds=seeds,
            max_steps=args.max_steps,
        )
    report["method_contract"] = {
        "deterministic_ik": args.ik_policy,
        "behavior_cloning": args.bc_policy,
        "bc_plus_residual": args.hybrid_policy,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"REPORT={args.output}")


if __name__ == "__main__":
    main()
