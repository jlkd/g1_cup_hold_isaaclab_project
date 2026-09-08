#!/usr/bin/env python3
"""Train the CPU-only NumPy behavior-cloning policy."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_ROOT = (
    PROJECT_ROOT / "source/g1_cup_hold_isaaclab/g1_cup_hold_isaaclab"
)
sys.path.insert(0, str(MODULE_ROOT))

from learning.bc_dataset import load_bc_dataset  # noqa: E402
from learning.bc_policy import train_bc_policy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/bc_dataset_v1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "logs/bc_demo_v1",
    )
    parser.add_argument(
        "--hidden-sizes",
        type=int,
        nargs="+",
        default=(128, 128),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if output.exists():
        if not args.force:
            raise FileExistsError(f"Refusing to overwrite training output: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    data = load_bc_dataset(args.dataset)
    policy, report = train_bc_policy(
        data,
        hidden_sizes=tuple(args.hidden_sizes),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
    )
    model_path = policy.save(output)
    report["dataset"] = str(args.dataset.expanduser().resolve())
    report["model"] = str(model_path)
    (output / "training_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["test"], indent=2))
    print(f"Wrote BC model: {model_path}")


if __name__ == "__main__":
    main()
