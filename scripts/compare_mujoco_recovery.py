#!/usr/bin/env python3
"""Compare zero-residual DMP-IK with bounded recovery PPO in MuJoCo."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO  # noqa: E402

from sim2sim.recovery_env import (  # noqa: E402
    EMPTY_CUP_MASS_KG,
    FILLED_CUP_MASS_KG,
    G1MujocoRecoveryEnv,
)


# Tiny one-sample MLP inference is slower and can oversubscribe the machine if
# each parallel evaluator creates a large BLAS thread pool.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_controller(
    *,
    plan: Path,
    model: PPO | None,
    episodes: int,
    seed: int,
    mass_kg: float,
    jitter_m: float,
    residual_limit_rad: float,
    hand_cup_friction: float,
    verbose_episodes: bool,
    max_contact_penetration_m: float,
) -> dict[str, Any]:
    env = G1MujocoRecoveryEnv(
        plan_path=plan,
        cup_mass_kg=mass_kg,
        cup_jitter_m=jitter_m,
        residual_limit_rad=residual_limit_rad,
        hand_cup_friction=hand_cup_friction,
        evaluate_full_sequence=True,
        max_contact_penetration_m=max_contact_penetration_m,
        seed=seed,
    )
    results: list[dict[str, Any]] = []
    for episode in range(episodes):
        observation, reset_info = env.reset(seed=seed + episode)
        terminated = truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            if model is None:
                action = np.zeros(14, dtype=np.float32)
            else:
                action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
        metrics = dict(info["episode_metrics"])
        metrics.update(
            {
                "episode": episode,
                "seed": seed + episode,
                "cup_spawn_xy_m": reset_info["cup_spawn_xy_m"],
                "return": total_reward,
                "hand_cup_friction": reset_info["hand_cup_friction"],
            }
        )
        results.append(metrics)
        if verbose_episodes:
            print(
                f"controller={'recovery' if model else 'baseline'} "
                f"episode={episode + 1}/{episodes} "
                f"success={int(metrics['success'])} "
                f"lift={metrics['max_lift_m']:.4f} "
                f"upright={metrics['final_upright']:.3f}",
                flush=True,
            )
    env.close()
    successes = sum(int(row["success"]) for row in results)
    metric_names = (
        "max_lift_m",
        "final_upright",
        "final_placement_error_m",
        "non_hand_contact_steps",
        "max_left_hand_contact_force_n",
        "max_right_hand_contact_force_n",
        "max_cup_contact_penetration_m",
        "max_hand_cup_penetration_m",
        "return",
    )
    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes,
        "aggregate": {
            f"mean_{name}": float(np.mean([row[name] for row in results]))
            for name in metric_names
        },
        "episode_results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz",
    )
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--verbose-episodes", action="store_true")
    parser.add_argument("--max-contact-penetration", type=float, default=0.006)
    parser.add_argument("--residual-limit-rad", type=float, default=0.06)
    parser.add_argument(
        "--frictions", type=float, nargs="+", default=(0.80, 0.87, 0.94)
    )
    parser.add_argument("--include-jitter5mm", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/sim2sim/recovery_comparison.json",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    checkpoint = args.checkpoint.expanduser().resolve()
    plan = args.plan.expanduser().resolve()
    model = PPO.load(checkpoint, device="cpu")
    if model.observation_space.shape != (62,) or model.action_space.shape != (14,):
        raise ValueError("checkpoint does not match the recovery 62-observation contract")

    conditions = [
        (
            f"{mass_name}_mu{coefficient:.2f}_jitter0.5mm",
            mass,
            0.0005,
            args.seed,
            coefficient,
        )
        for friction_index, coefficient in enumerate(args.frictions)
        for mass_index, (mass_name, mass) in enumerate(
            (("empty", EMPTY_CUP_MASS_KG), ("filled", FILLED_CUP_MASS_KG))
        )
    ]
    if args.include_jitter5mm:
        conditions.extend(
            (
                f"{mass_name}_mu0.94_jitter5mm",
                mass,
                0.005,
                args.seed,
                0.94,
            )
            for mass_index, (mass_name, mass) in enumerate(
                (("empty", EMPTY_CUP_MASS_KG), ("filled", FILLED_CUP_MASS_KG))
            )
        )
    rows: list[dict[str, Any]] = []
    for name, mass, jitter, seed, coefficient in conditions:
        baseline = run_controller(
            plan=plan,
            model=None,
            episodes=args.episodes,
            seed=seed,
            mass_kg=mass,
            jitter_m=jitter,
            residual_limit_rad=args.residual_limit_rad,
            hand_cup_friction=coefficient,
            verbose_episodes=args.verbose_episodes,
            max_contact_penetration_m=args.max_contact_penetration,
        )
        recovery = run_controller(
            plan=plan,
            model=model,
            episodes=args.episodes,
            seed=seed,
            mass_kg=mass,
            jitter_m=jitter,
            residual_limit_rad=args.residual_limit_rad,
            hand_cup_friction=coefficient,
            verbose_episodes=args.verbose_episodes,
            max_contact_penetration_m=args.max_contact_penetration,
        )
        rows.append(
            {
                "condition": name,
                "cup_mass_kg": mass,
                "cup_jitter_m": jitter,
                "seed_start": seed,
                "hand_cup_friction": coefficient,
                "baseline": baseline,
                "recovery": recovery,
                "recovery_minus_baseline_percentage_points": 100.0
                * (recovery["success_rate"] - baseline["success_rate"]),
            }
        )
    selected_rows = []
    for row in rows:
        empty_variant = abs(row["cup_mass_kg"] - EMPTY_CUP_MASS_KG) < 1.0e-6
        selected_name = "recovery" if empty_variant else "baseline"
        selected = row[selected_name]
        selected_rows.append(
            {
                "condition": row["condition"],
                "selected_controller": selected_name,
                "successes": selected["successes"],
                "episodes": selected["episodes"],
                "success_rate": selected["success_rate"],
            }
        )
    hybrid_successes = sum(row["successes"] for row in selected_rows)
    hybrid_episodes = sum(row["episodes"] for row in selected_rows)
    report = {
        "schema_version": "g1-mujoco-recovery-comparison-v1",
        "method": "bounded-contact-feedback-ppo-around-contact-optimized-dmp-ik",
        "policy_scope": (
            "PPO residuals through retrieval only; after certified retrieval the "
            "environment disables residuals and executes nominal lower/return/release"
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "plan": str(plan),
        "plan_sha256": sha256(plan),
        "paired_spawn_seeds": True,
        "common_spawn_seeds_across_conditions": True,
        "residual_limit_rad": args.residual_limit_rad,
        "max_contact_penetration_m": args.max_contact_penetration,
        "success_contract": (
            "hand-only bilateral contact + >=0.10 m lift + upright >0.85 + "
            "speed <0.25 m/s for >=0.30 s, followed by completed nominal "
            "lower/return/release; contact penetration <= configured limit; "
            "no final cup-pose or upright requirement"
        ),
        "conditions": rows,
        "mass_gated_hybrid": {
            "rule": "recovery for configured empty-cup tasks; nominal for filled",
            "requires_known_payload_variant": True,
            "successes": hybrid_successes,
            "episodes": hybrid_episodes,
            "success_rate": hybrid_successes / hybrid_episodes,
            "conditions": selected_rows,
        },
        "deployment_approved": False,
    }
    destination = args.output.expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    compact = {
        row["condition"]: {
            "baseline": f"{row['baseline']['successes']}/{row['baseline']['episodes']}",
            "recovery": f"{row['recovery']['successes']}/{row['recovery']['episodes']}",
            "delta_percentage_points": row[
                "recovery_minus_baseline_percentage_points"
            ],
        }
        for row in rows
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    print(f"Wrote {destination.resolve()}")


if __name__ == "__main__":
    main()
