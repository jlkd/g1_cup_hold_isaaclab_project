#!/usr/bin/env python3
"""Visualize baseline, Recovery PPO, or mass-gated G1 cup retrieval in MuJoCo."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO  # noqa: E402

from sim2sim.recovery_env import (  # noqa: E402
    EMPTY_CUP_MASS_KG,
    FILLED_CUP_MASS_KG,
    G1MujocoRecoveryEnv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "logs/mujoco_recovery_retrieval_material_v3_safe/model.zip"
        ),
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=(
            PROJECT_ROOT
            / "assets/generated/dmp_ik_retrieval_cem_material_robust.npz"
        ),
    )
    parser.add_argument(
        "--controller",
        choices=("recovery", "baseline", "mass-gated"),
        default="mass-gated",
    )
    parser.add_argument("--cup-mass", choices=("empty", "filled"), default="empty")
    parser.add_argument("--friction", type=float, default=0.94)
    parser.add_argument("--cup-jitter", type=float, default=0.0005)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=27301)
    parser.add_argument("--residual-limit-rad", type=float, default=0.03)
    parser.add_argument("--max-contact-penetration", type=float, default=0.006)
    parser.add_argument("--hold-end-seconds", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    if args.hold_end_seconds < 0.0:
        raise ValueError("hold-end-seconds must be non-negative")

    mass_kg = (
        EMPTY_CUP_MASS_KG if args.cup_mass == "empty" else FILLED_CUP_MASS_KG
    )
    selected_controller = args.controller
    if selected_controller == "mass-gated":
        selected_controller = "recovery" if args.cup_mass == "empty" else "baseline"

    model = None
    if selected_controller == "recovery":
        model = PPO.load(args.checkpoint.expanduser().resolve(), device="cpu")
        if model.observation_space.shape != (62,) or model.action_space.shape != (14,):
            raise ValueError("checkpoint does not match the Recovery policy contract")

    env = G1MujocoRecoveryEnv(
        plan_path=args.plan,
        cup_mass_kg=mass_kg,
        cup_jitter_m=args.cup_jitter,
        hand_cup_friction=args.friction,
        residual_limit_rad=args.residual_limit_rad,
        max_contact_penetration_m=args.max_contact_penetration,
        evaluate_full_sequence=True,
        seed=args.seed,
    )

    from mujoco import viewer as mujoco_viewer

    print(
        f"VISUAL controller={selected_controller} cup={args.cup_mass} "
        f"mu={args.friction:.2f} jitter=+/-{1000.0 * args.cup_jitter:.1f}mm",
        flush=True,
    )
    try:
        for episode in range(args.episodes):
            observation, reset_info = env.reset(seed=args.seed + episode)
            terminated = truncated = False
            info = {}
            user_closed = False
            with mujoco_viewer.launch_passive(env.model, env.data) as active_viewer:
                active_viewer.cam.lookat[:] = (0.42, 0.02, 0.88)
                active_viewer.cam.distance = 1.55
                active_viewer.cam.azimuth = 132.0
                active_viewer.cam.elevation = -18.0
                while not (terminated or truncated):
                    if not active_viewer.is_running():
                        user_closed = True
                        break
                    started = time.perf_counter()
                    if model is None:
                        action = np.zeros(14, dtype=np.float32)
                    else:
                        action, _ = model.predict(observation, deterministic=True)
                    observation, _, terminated, truncated, info = env.step(action)
                    active_viewer.sync()
                    time.sleep(
                        max(0.0, env.policy_dt_s - (time.perf_counter() - started))
                    )
                if not user_closed and args.hold_end_seconds > 0.0:
                    deadline = time.monotonic() + args.hold_end_seconds
                    while active_viewer.is_running() and time.monotonic() < deadline:
                        active_viewer.sync()
                        time.sleep(0.02)
            if user_closed:
                print("Viewer closed by user.", flush=True)
                break
            metrics = info["episode_metrics"]
            print(
                f"RESULT episode={episode + 1}/{args.episodes} "
                f"success={int(metrics['success'])} "
                f"sequence_completed={int(metrics['sequence_completed'])} "
                f"max_lift={metrics['max_lift_m']:.4f}m "
                f"max_hand_cup_penetration="
                f"{1000.0 * metrics['max_hand_cup_penetration_m']:.2f}mm "
                f"final_upright={metrics['final_upright']:.3f} "
                f"spawn_xy={reset_info['cup_spawn_xy_m']}",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
