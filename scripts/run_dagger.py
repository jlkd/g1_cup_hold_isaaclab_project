#!/usr/bin/env python3
"""Aggregate oracle labels and train a portable CPU DAgger reference policy."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

# Make accidental torch adapter imports CPU-only before importing any plugin.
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

from hybrid_learning.dagger import (  # noqa: E402
    BetaSchedule,
    DAggerDataset,
    collect_dagger_iteration,
)
from hybrid_learning.policies import load_policy  # noqa: E402


def python_object(locator: str):
    if ":" not in locator:
        raise ValueError("factory must use module:attribute syntax")
    module_name, attribute = locator.split(":", 1)
    value = importlib.import_module(module_name)
    for part in attribute.split("."):
        value = getattr(value, part)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-dataset", type=Path, required=True)
    parser.add_argument(
        "--append-dataset",
        type=Path,
        action="append",
        default=[],
        help="pre-collected oracle batch using observations/actions NPZ keys",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--l2", type=float, default=1.0e-4)
    parser.add_argument("--iterations", type=int, default=0)
    parser.add_argument("--episodes-per-iteration", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--beta-start", type=float, default=1.0)
    parser.add_argument("--beta-decay", type=float, default=0.5)
    parser.add_argument("--beta-min", type=float, default=0.0)
    parser.add_argument(
        "--environment-factory",
        help="zero-argument CPU Gym environment factory as module:attribute",
    )
    parser.add_argument(
        "--expert-policy",
        help="policy spec (npz:, bc:, or python:module:factory)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = DAggerDataset.load(args.seed_dataset)
    for path in args.append_dataset:
        dataset.append(DAggerDataset.load(path))

    schedule = BetaSchedule(args.beta_start, args.beta_decay, args.beta_min)
    policy = dataset.fit_ridge(l2=args.l2)
    iteration_metrics: list[dict] = []
    if args.iterations:
        if not args.environment_factory or not args.expert_policy:
            raise ValueError(
                "online iterations require --environment-factory and --expert-policy"
            )
        factory = python_object(args.environment_factory)
        environment = factory()
        expert = load_policy(args.expert_policy)
        try:
            for iteration in range(args.iterations):
                batch, metrics = collect_dagger_iteration(
                    environment,
                    expert,
                    policy,
                    iteration=iteration,
                    episodes=args.episodes_per_iteration,
                    max_steps=args.max_steps,
                    seed=args.seed + 10_000 * iteration,
                    beta=schedule.value(iteration),
                )
                dataset.append(batch)
                batch.save(args.output / f"oracle_batch_{iteration:03d}.npz")
                policy = dataset.fit_ridge(l2=args.l2)
                policy.save(args.output / f"policy_{iteration:03d}.npz")
                iteration_metrics.append(metrics)
                print(json.dumps(metrics, sort_keys=True), flush=True)
        finally:
            if hasattr(environment, "close"):
                environment.close()

    dataset_path = dataset.save(args.output / "aggregated_dataset.npz")
    policy_path = policy.save(args.output / "policy.npz")
    report = {
        "cpu_only": True,
        "dataset": str(dataset_path),
        "policy": str(policy_path),
        "dataset_summary": dataset.summary(),
        "dagger_iterations": iteration_metrics,
        "important": (
            "The NumPy ridge model validates DAgger plumbing. Retrain the nonlinear "
            "BCPolicy on aggregated_dataset.npz before simulation acceptance."
        ),
    }
    report_path = args.output / "dagger_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"AGGREGATED_DATASET={dataset_path}")
    print(f"REFERENCE_POLICY={policy_path}")
    print(f"REPORT={report_path}")


if __name__ == "__main__":
    main()
