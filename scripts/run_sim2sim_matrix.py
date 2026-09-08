#!/usr/bin/env python3
"""Run the core or extended G1 DMP-IK MuJoCo robustness matrix."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sim2sim.mujoco_replay import MujocoReplayConfig, run_replay  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz",
    )
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/sim2sim/matrix",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = MujocoReplayConfig(
        plan_path=args.plan,
        episodes=args.episodes,
        output_path=None,
    )
    conditions: list[tuple[str, MujocoReplayConfig, Path | None]] = [
        (
            "empty_nominal",
            base,
            PROJECT_ROOT / "logs/hybrid_compare/dmp_ik_nominal_192.json",
        ),
        (
            "filled_nominal",
            replace(base, cup_mass_kg=0.4491, cup_variant="filled"),
            PROJECT_ROOT / "logs/hybrid_compare/dmp_ik_filled_nominal_192.json",
        ),
        (
            "empty_jitter5mm",
            replace(base, cup_jitter_m=0.005, seed=137),
            PROJECT_ROOT
            / "logs/hybrid_compare/dmp_ik_empty_jitter5mm_seed137_192.json",
        ),
    ]
    if args.extended:
        conditions.extend(
            (
                ("clearance_25cm", replace(base, table_clearance_m=0.25), None),
                ("clearance_31cm", replace(base, table_clearance_m=0.31), None),
                ("friction_80pct", replace(base, friction_scale=0.8), None),
                ("friction_120pct", replace(base, friction_scale=1.2), None),
                (
                    "actuator_strength_90pct",
                    replace(base, actuator_strength_scale=0.9),
                    None,
                ),
                (
                    "actuator_strength_110pct",
                    replace(base, actuator_strength_scale=1.1),
                    None,
                ),
                ("control_delay_20ms", replace(base, control_delay_s=0.020), None),
            )
        )

    rows = []
    for name, condition, isaac_report in conditions:
        report_path = output_dir / f"{name}.json"
        report = run_replay(
            replace(
                condition,
                isaac_report_path=(
                    isaac_report if isaac_report is not None and isaac_report.is_file() else None
                ),
                output_path=report_path,
            )
        )
        row = {
            "condition": name,
            "successes": report["successes"],
            "episodes": report["episodes"],
            "success_rate": report["success_rate"],
            "mean_tracking_rms_rad": report["aggregate"][
                "mean_arm_tracking_rms_rad"
            ],
            "mean_max_lift_m": report["aggregate"]["mean_max_lift_m"],
            "mean_final_upright": report["aggregate"]["mean_final_upright"],
            "report": str(report_path.resolve()),
        }
        if "isaac_comparison" in report:
            row["isaac_success_rate"] = report["isaac_comparison"][
                "isaac_success_rate"
            ]
            row["gap_percentage_points"] = report["isaac_comparison"][
                "mujoco_minus_isaac_percentage_points"
            ]
        rows.append(row)

    summary = {
        "schema_version": "g1-sim2sim-matrix-summary-v1",
        "episodes_per_condition": args.episodes,
        "extended": args.extended,
        "acceptance_gate": {
            "minimum_success_rate": 0.90,
            "maximum_absolute_isaac_gap_percentage_points": 5.0,
        },
        "conditions": rows,
        "all_conditions_pass_90pct": all(row["success_rate"] >= 0.90 for row in rows),
        "deployment_approved": False,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
