#!/usr/bin/env python3
"""Screen explicit rubber-hand/PMMA-cup friction without changing other contacts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sim2sim.material_friction import MaterialRange, pair_candidates  # noqa: E402
from sim2sim.mujoco_replay import MujocoReplayConfig, run_replay  # noqa: E402


MASSES = (("empty", 0.1547), ("filled", 0.4491))


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _compact(report: dict, *, candidate: dict, mass_name: str) -> dict:
    episodes = report["episode_results"]
    return {
        **candidate,
        "cup_variant": mass_name,
        "episodes": report["episodes"],
        "successes": report["successes"],
        "success_rate": report["success_rate"],
        "bilateral_rate": float(np.mean([row["bilateral_once"] for row in episodes])),
        "lifted_rate": float(np.mean([row["lifted_once"] for row in episodes])),
        "mean_max_lift_m": report["aggregate"]["mean_max_lift_m"],
        "mean_final_upright": report["aggregate"]["mean_final_upright"],
        "mean_final_placement_error_m": report["aggregate"][
            "mean_final_placement_error_m"
        ],
        "mean_non_hand_robot_contact_steps": float(
            np.mean([row["non_hand_robot_contact_steps"] for row in episodes])
        ),
        "unstable_episode_rate": float(
            np.mean(
                [
                    row["max_lift_m"] > 0.50
                    or row["final_placement_error_m"] > 0.75
                    for row in episodes
                ]
            )
        ),
    }


def _rank_key(row: dict) -> tuple[float, ...]:
    return (
        row["success_rate"],
        -row["unstable_episode_rate"],
        row["lifted_rate"],
        row["bilateral_rate"],
        row["mean_max_lift_m"],
        row["mean_final_upright"],
        -row["mean_final_placement_error_m"],
        -row["mean_non_hand_robot_contact_steps"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz",
    )
    parser.add_argument("--pmma-low", type=float, default=0.40)
    parser.add_argument("--pmma-high", type=float, default=0.50)
    parser.add_argument("--rubber-low", type=float, default=0.80)
    parser.add_argument("--rubber-high", type=float, default=0.94)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--cup-jitter", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/sim2sim/material_friction_v1",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError("episodes must be positive")

    pmma = MaterialRange("PMMA", args.pmma_low, args.pmma_high)
    rubber = MaterialRange("rubber", args.rubber_low, args.rubber_high)
    candidates = pair_candidates(pmma, rubber)
    rows: list[dict] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    conditions = [
        {
            **asdict(candidate),
            "name": candidate.name,
            "explicit_pair": True,
        }
        for candidate in candidates
    ]
    conditions.append(
        {
            "rule": "legacy_geom_max",
            "level": "control",
            "coefficient": None,
            "pmma": None,
            "rubber": None,
            "name": "legacy_geom_max_control",
            "explicit_pair": False,
        }
    )

    for condition_index, condition in enumerate(conditions):
        for mass_index, (mass_name, mass_kg) in enumerate(MASSES):
            report_path = args.output_dir / f"{condition['name']}__{mass_name}.json"
            report = run_replay(
                MujocoReplayConfig(
                    plan_path=args.plan,
                    cup_mass_kg=mass_kg,
                    cup_variant=mass_name,
                    cup_jitter_m=args.cup_jitter,
                    episodes=args.episodes,
                    seed=args.seed + 1000 * condition_index + 100 * mass_index,
                    hand_cup_friction=condition["coefficient"],
                    output_path=report_path,
                )
            )
            rows.append(_compact(report, candidate=condition, mass_name=mass_name))

    candidate_names = {candidate.name for candidate in candidates}
    combined: list[dict] = []
    for name in sorted(candidate_names):
        members = [row for row in rows if row["name"] == name]
        combined.append(
            {
                "name": name,
                "rule": members[0]["rule"],
                "level": members[0]["level"],
                "coefficient": members[0]["coefficient"],
                "episodes": sum(row["episodes"] for row in members),
                "successes": sum(row["successes"] for row in members),
                "success_rate": sum(row["successes"] for row in members)
                / sum(row["episodes"] for row in members),
                "bilateral_rate": float(np.mean([row["bilateral_rate"] for row in members])),
                "lifted_rate": float(np.mean([row["lifted_rate"] for row in members])),
                "mean_max_lift_m": float(
                    np.mean([row["mean_max_lift_m"] for row in members])
                ),
                "mean_final_upright": float(
                    np.mean([row["mean_final_upright"] for row in members])
                ),
                "mean_final_placement_error_m": float(
                    np.mean([row["mean_final_placement_error_m"] for row in members])
                ),
                "mean_non_hand_robot_contact_steps": float(
                    np.mean(
                        [row["mean_non_hand_robot_contact_steps"] for row in members]
                    )
                ),
                "unstable_episode_rate": float(
                    np.mean([row["unstable_episode_rate"] for row in members])
                ),
            }
        )
    ranked = sorted(combined, key=_rank_key, reverse=True)
    summary = {
        "schema_version": "g1-hand-cup-material-friction-screen-v1",
        "purpose": "sensitivity screen; not an empirical identification of interface friction",
        "material_inputs": {"pmma": asdict(pmma), "rubber": asdict(rubber)},
        "combination_assumptions": {
            "multiply": "mu_pair = mu_PMMA * mu_rubber",
            "average": "mu_pair = (mu_PMMA + mu_rubber) / 2",
            "rubber_dominant": "mu_pair = mu_rubber",
            "legacy_geom_max": "MuJoCo dynamic geom combination, retained only as control",
        },
        "plan": str(args.plan.expanduser().resolve()),
        "episodes_per_mass_condition": args.episodes,
        "cup_jitter_m": args.cup_jitter,
        "per_mass_results": rows,
        "candidate_ranking": ranked,
        "selected_for_contact_path_search": ranked[0],
        "selection_rule": (
            "lexicographic: success, lift, bilateral contact, max lift, upright, "
            "placement error, non-hand contact"
        ),
        "warning": (
            "A higher simulation score does not identify the real coefficient. "
            "Validate the selected neighborhood with a controlled slip test."
        ),
    }
    summary_path = args.output_dir / "summary.json"
    _write_json(summary, summary_path)
    print("\nCombined candidate ranking:")
    for row in ranked:
        print(
            f"{row['name']:24s} mu={row['coefficient']:.4f} "
            f"success={row['successes']}/{row['episodes']} "
            f"unstable={100.0 * row['unstable_episode_rate']:.1f}% "
            f"bilateral={100.0 * row['bilateral_rate']:.1f}% "
            f"lifted={100.0 * row['lifted_rate']:.1f}% "
            f"max_lift={row['mean_max_lift_m']:.4f}m"
        )
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
