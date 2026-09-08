#!/usr/bin/env python3
"""Compare original and contact-optimized plans over mass/friction conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sim2sim.mujoco_replay import MujocoReplayConfig, run_replay  # noqa: E402


MASSES = (("empty", 0.1547), ("filled", 0.4491))


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original-plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz",
    )
    parser.add_argument(
        "--optimized-plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_contact_cem_strict_mu094.npz",
    )
    parser.add_argument(
        "--frictions", type=float, nargs="+", default=(0.80, 0.87, 0.94)
    )
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--cup-jitter", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/sim2sim/contact_path_comparison_v1",
    )
    args = parser.parse_args()
    plans = (("original_dmp", args.original_plan), ("contact_cem", args.optimized_plan))
    rows: list[dict] = []
    condition_index = 0
    for plan_name, plan_path in plans:
        for coefficient in args.frictions:
            for mass_name, mass_kg in MASSES:
                condition_index += 1
                report_path = args.output_dir / (
                    f"{plan_name}__mu{coefficient:.3f}__{mass_name}.json"
                )
                report = run_replay(
                    MujocoReplayConfig(
                        plan_path=plan_path,
                        cup_mass_kg=mass_kg,
                        cup_variant=mass_name,
                        cup_jitter_m=args.cup_jitter,
                        episodes=args.episodes,
                        seed=args.seed + 1000 * condition_index,
                        hand_cup_friction=coefficient,
                        output_path=report_path,
                    )
                )
                episodes = report["episode_results"]
                rows.append(
                    {
                        "plan": plan_name,
                        "plan_path": str(plan_path.expanduser().resolve()),
                        "hand_cup_friction": coefficient,
                        "cup_variant": mass_name,
                        "episodes": report["episodes"],
                        "successes": report["successes"],
                        "success_rate": report["success_rate"],
                        "hand_only_rate": float(
                            np.mean([row["hand_only_retrieval"] for row in episodes])
                        ),
                        "upright_path_rate": float(
                            np.mean([row["upright_to_retrieval"] for row in episodes])
                        ),
                        "sequence_completion_rate": float(
                            np.mean([row["sequence_completed"] for row in episodes])
                        ),
                        "bilateral_rate": float(
                            np.mean([row["bilateral_once"] for row in episodes])
                        ),
                        "lifted_rate": float(
                            np.mean([row["lifted_once"] for row in episodes])
                        ),
                        "mean_max_lift_m": report["aggregate"]["mean_max_lift_m"],
                        "mean_final_upright": report["aggregate"]["mean_final_upright"],
                        "mean_final_placement_error_m": report["aggregate"][
                            "mean_final_placement_error_m"
                        ],
                    }
                )
    summary = {
        "schema_version": "g1-contact-path-comparison-v1",
        "strict_success_contract": {
            "objective": (
                "retrieve safely, then execute lower/return/release; final cup "
                "pose and uprightness are not required"
            ),
            "bilateral_rubber_hand_contact": True,
            "minimum_lift_m": 0.10,
            "minimum_upright_throughout": 0.85,
            "maximum_non_hand_robot_contact_steps": 0,
            "maximum_retrieval_speed_m_s": 0.25,
            "required_stable_duration_s": 0.30,
            "retrieval_gate_end_phase": "lower_start",
            "required_sequence_end_phase": "release",
            "final_cup_pose_required": False,
            "final_cup_upright_required": False,
        },
        "cup_jitter_m": args.cup_jitter,
        "episodes_per_condition": args.episodes,
        "results": rows,
        "deployment_approved": False,
    }
    summary_path = args.output_dir / "summary.json"
    _write_json(summary, summary_path)
    print("\nStrict contact-path comparison:")
    for row in rows:
        print(
            f"{row['plan']:12s} mu={row['hand_cup_friction']:.2f} "
            f"{row['cup_variant']:6s} success={row['successes']}/{row['episodes']} "
            f"hand_only={100.0 * row['hand_only_rate']:.0f}% "
            f"upright_path={100.0 * row['upright_path_rate']:.0f}% "
            f"lifted={100.0 * row['lifted_rate']:.0f}% "
            f"sequence={100.0 * row['sequence_completion_rate']:.0f}%"
        )
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
