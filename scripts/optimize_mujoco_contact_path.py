#!/usr/bin/env python3
"""Use CEM to find a contact-consistent wrist path for both cup masses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_control import AbsoluteJointTargetPlan  # noqa: E402
from sim2sim.contact_path_optimization import (  # noqa: E402
    WRIST_JOINT_INDICES,
    apply_wrist_knot_residuals,
    score_contact_episode,
)
from sim2sim.mujoco_replay import (  # noqa: E402
    DEFAULT_PRIOR,
    MujocoReplayConfig,
    _episode,
    _reset_episode,
    build_model,
)
from sim2sim.plan_audit import audit_plan  # noqa: E402


MASSES = (("empty", 0.1547), ("filled", 0.4491))


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _joint_limits(bundle: Any, plan: AbsoluteJointTargetPlan) -> tuple[np.ndarray, np.ndarray]:
    lower = np.empty(14, dtype=np.float64)
    upper = np.empty(14, dtype=np.float64)
    for index, name in enumerate(plan.joint_names):
        joint_id = mujoco.mj_name2id(bundle.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lower[index], upper[index] = bundle.model.jnt_range[joint_id]
    return lower + 0.01, upper - 0.01


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz",
    )
    parser.add_argument("--hand-cup-friction", type=float, default=0.94)
    parser.add_argument(
        "--train-frictions",
        type=float,
        nargs="+",
        default=None,
        help="explicit hand-cup coefficients used for robust training",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--elite", type=int, default=8)
    parser.add_argument("--initial-std-rad", type=float, default=0.06)
    parser.add_argument("--residual-limit-rad", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument(
        "--train-jitter",
        type=float,
        default=0.0,
        help="component-wise cup XY offset used for robust optimization",
    )
    parser.add_argument(
        "--jitter-samples",
        type=int,
        default=1,
        help="1=center; 2=opposite XY corners; 4=all XY corners",
    )
    parser.add_argument(
        "--output-plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_contact_cem_mu094.npz",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "outputs/sim2sim/contact_path_cem_mu094.json",
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.population < 4:
        raise ValueError("iterations and population must be positive")
    if not 1 <= args.elite < args.population:
        raise ValueError("elite must be in [1, population)")
    if not 0.01 <= args.initial_std_rad <= args.residual_limit_rad:
        raise ValueError("initial std must be positive and no larger than the limit")
    if not 0.02 <= args.residual_limit_rad <= 0.30:
        raise ValueError("residual limit must be in [0.02, 0.30] rad")
    if not 0.0 <= args.train_jitter <= 0.01:
        raise ValueError("train jitter must be in [0, 0.01] m")
    if args.jitter_samples not in (1, 2, 4):
        raise ValueError("jitter samples must be 1, 2, or 4")
    training_frictions = tuple(
        args.train_frictions or (args.hand_cup_friction,)
    )
    if any(not 0.05 <= value <= 3.0 for value in training_frictions):
        raise ValueError("all training frictions must be in [0.05, 3.0]")

    plan_path = args.plan.expanduser().resolve()
    base_plan = AbsoluteJointTargetPlan.load(plan_path)
    prior_path = Path(DEFAULT_PRIOR).resolve()
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    timeline = {row["phase"]: float(row["time_s"]) for row in prior["timeline"]}
    knot_times = np.asarray(
        (
            base_plan.time_s[0],
            timeline["contact"],
            timeline["bilateral_hold"],
            timeline["lift_start"],
            timeline["lower_start"],
            float(prior["placement_repair"]["place_time_s"]),
            base_plan.time_s[-1],
        ),
        dtype=np.float64,
    )
    internal_shape = (len(knot_times) - 2, len(WRIST_JOINT_INDICES))
    vector_size = int(np.prod(internal_shape))

    bundles: dict[tuple[float, str], Any] = {}
    configs: dict[tuple[float, str], MujocoReplayConfig] = {}
    for coefficient in training_frictions:
        for name, mass in MASSES:
            config = MujocoReplayConfig(
                plan_path=plan_path,
                cup_mass_kg=mass,
                cup_variant=name,
                cup_jitter_m=0.0,
                episodes=1,
                seed=args.seed,
                hand_cup_friction=coefficient,
            )
            key = (coefficient, name)
            configs[key] = config
            bundles[key] = build_model(config, base_plan)
    first_key = (training_frictions[0], MASSES[0][0])
    lower, upper = _joint_limits(bundles[first_key], base_plan)
    if args.jitter_samples == 1 or args.train_jitter == 0.0:
        training_offsets = ((0.0, 0.0),)
    elif args.jitter_samples == 2:
        training_offsets = (
            (-args.train_jitter, -args.train_jitter),
            (+args.train_jitter, +args.train_jitter),
        )
    else:
        training_offsets = tuple(
            (dx, dy)
            for dx in (-args.train_jitter, +args.train_jitter)
            for dy in (-args.train_jitter, +args.train_jitter)
        )

    def make_plan(vector: np.ndarray):
        return apply_wrist_knot_residuals(
            base_plan,
            knot_times_s=knot_times,
            internal_knots_rad=vector.reshape(internal_shape),
            joint_lower_rad=lower,
            joint_upper_rad=upper,
        )

    def evaluate(vector: np.ndarray) -> tuple[float, dict[str, Any], Any]:
        generated = make_plan(vector)
        per_mass: dict[str, dict[str, Any]] = {}
        scores: list[float] = []
        for name, _ in MASSES:
            scenario_rows: list[dict[str, Any]] = []
            scenario_scores: list[float] = []
            for coefficient in training_frictions:
                key = (coefficient, name)
                for dx, dy in training_offsets:
                    cup_x = configs[key].cup_x_m + dx
                    cup_y = configs[key].cup_y_m + dy
                    data = _reset_episode(
                        bundles[key], generated.plan, cup_x, cup_y
                    )
                    result, _ = _episode(
                        bundles[key],
                        generated.plan,
                        prior,
                        data=data,
                        cup_x=cup_x,
                        cup_y=cup_y,
                        config=configs[key],
                        viewer=None,
                        capture_trace=False,
                    )
                    scenario_score = score_contact_episode(
                        result, timeline["lower_start"]
                    )
                    scenario_scores.append(scenario_score)
                    scenario_rows.append(
                        {
                            "hand_cup_friction": coefficient,
                            "cup_offset_xy_m": [dx, dy],
                            "score": scenario_score,
                            **result,
                        }
                    )
            mass_score = 0.5 * float(np.mean(scenario_scores)) + 0.5 * float(
                np.min(scenario_scores)
            )
            worst_index = int(np.argmin(scenario_scores))
            scores.append(mass_score)
            per_mass[name] = {
                **scenario_rows[worst_index],
                "score": mass_score,
                "worst_scenario_score": scenario_scores[worst_index],
                "scenario_results": scenario_rows,
            }
        regularization = (
            1.0 * (generated.residual_rms_rad / 0.10) ** 2
            + 10.0 * generated.joint_limit_clip_rms_rad
            + 0.10 * generated.maximum_residual_velocity_rad_s
        )
        robust_score = 0.5 * float(np.mean(scores)) + 0.5 * float(np.min(scores))
        return robust_score - regularization, per_mass, generated

    rng = np.random.default_rng(args.seed)
    mean = np.zeros(vector_size, dtype=np.float64)
    std = np.full(vector_size, args.initial_std_rad, dtype=np.float64)
    best_vector = mean.copy()
    best_score, best_metrics, best_generated = evaluate(best_vector)
    baseline = {
        "score": best_score,
        "per_mass": best_metrics,
        "trajectory": {
            "residual_rms_rad": best_generated.residual_rms_rad,
            "residual_peak_rad": best_generated.residual_peak_rad,
        },
    }
    history: list[dict[str, Any]] = []
    print(f"baseline robust_score={best_score:.3f}", flush=True)

    for iteration in range(args.iterations):
        population = rng.normal(mean, std, size=(args.population, vector_size))
        population = np.clip(
            population, -args.residual_limit_rad, args.residual_limit_rad
        )
        population[0] = best_vector
        scored: list[tuple[float, np.ndarray, dict[str, Any], Any]] = []
        for candidate in population:
            score, metrics, generated = evaluate(candidate)
            scored.append((score, candidate.copy(), metrics, generated))
        scored.sort(key=lambda row: row[0], reverse=True)
        elites = np.stack([row[1] for row in scored[: args.elite]])
        elite_mean = np.mean(elites, axis=0)
        elite_std = np.std(elites, axis=0)
        mean = 0.25 * mean + 0.75 * elite_mean
        std = np.clip(0.25 * std + 0.75 * elite_std, 0.006, args.residual_limit_rad)
        if scored[0][0] > best_score:
            best_score, best_vector, best_metrics, best_generated = scored[0]
        history.append(
            {
                "iteration": iteration + 1,
                "best_score": best_score,
                "population_best_score": scored[0][0],
                "population_median_score": float(np.median([row[0] for row in scored])),
                "mean_std_rad": float(np.mean(std)),
                "best_per_mass": best_metrics,
            }
        )
        brief = ", ".join(
            f"{name}:lift={row['max_lift_m']:.3f},upright={row['final_upright']:.3f},"
            f"retrieval_nonhand={row['retrieval_non_hand_contact_steps']}"
            for name, row in best_metrics.items()
        )
        print(
            f"iteration={iteration + 1}/{args.iterations} best={best_score:.3f} "
            f"std={np.mean(std):.4f} {brief}",
            flush=True,
        )

    output_plan = best_generated.plan.save(args.output_plan)
    kinematic_audit = audit_plan(output_plan, configs[first_key].urdf_path)
    report = {
        "schema_version": "g1-mujoco-contact-path-cem-v1",
        "method": "CEM time-varying wrist residual around DMP-IK",
        "task_objective": (
            "retrieve safely, then execute lower/return/release; final cup pose "
            "and uprightness are not required"
        ),
        "base_plan": str(plan_path),
        "output_plan": str(output_plan.resolve()),
        "hand_cup_friction": args.hand_cup_friction,
        "training_hand_cup_frictions": list(training_frictions),
        "training_masses_kg": {name: mass for name, mass in MASSES},
        "optimizer": {
            "iterations": args.iterations,
            "population": args.population,
            "elite": args.elite,
            "initial_std_rad": args.initial_std_rad,
            "residual_limit_rad": args.residual_limit_rad,
            "seed": args.seed,
            "train_jitter_m": args.train_jitter,
            "training_offsets_xy_m": [list(row) for row in training_offsets],
            "training_hand_cup_frictions": list(training_frictions),
            "knot_times_s": knot_times.tolist(),
            "wrist_joint_indices": list(WRIST_JOINT_INDICES),
            "internal_knots_rad": best_vector.reshape(internal_shape).tolist(),
        },
        "baseline": baseline,
        "best": {
            "score": best_score,
            "per_mass": best_metrics,
            "trajectory": {
                "residual_rms_rad": best_generated.residual_rms_rad,
                "residual_peak_rad": best_generated.residual_peak_rad,
                "joint_limit_clip_rms_rad": best_generated.joint_limit_clip_rms_rad,
                "maximum_residual_velocity_rad_s": (
                    best_generated.maximum_residual_velocity_rad_s
                ),
            },
        },
        "kinematic_audit": kinematic_audit,
        "history": history,
        "robot_command_capable": False,
        "deployment_approved": False,
    }
    _write_json(report, args.report)
    print(f"Output plan: {output_plan.resolve()}")
    print(f"Report: {args.report.resolve()}")
    print(f"Kinematic gate: {kinematic_audit['kinematic_gate_pass']}")


if __name__ == "__main__":
    main()
