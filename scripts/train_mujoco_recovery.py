#!/usr/bin/env python3
"""Train bounded contact-feedback PPO recovery around the DMP-IK plan."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from sim2sim.recovery_env import G1MujocoRecoveryEnv  # noqa: E402


class RecoveryProgressCallback(BaseCallback):
    def __init__(self, interval: int = 25_000) -> None:
        super().__init__()
        self.interval = interval
        self.next_report = interval
        self.completed = 0
        self.successes = 0

    def _on_training_start(self) -> None:
        self.next_report = (
            self.num_timesteps // self.interval + 1
        ) * self.interval

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", ()):
            metrics = info.get("episode_metrics") if isinstance(info, dict) else None
            if metrics:
                self.completed += 1
                self.successes += int(metrics["success"])
        if self.num_timesteps >= self.next_report:
            rate = self.successes / max(self.completed, 1)
            mean_return = 0.0
            if self.model.ep_info_buffer:
                mean_return = sum(item["r"] for item in self.model.ep_info_buffer) / len(
                    self.model.ep_info_buffer
                )
            print(
                f"TRAIN timesteps={self.num_timesteps} episodes={self.completed} "
                f"success_rate={rate:.3f} recent_mean_return={mean_return:.2f}",
                flush=True,
            )
            self.completed = 0
            self.successes = 0
            self.next_report += self.interval
        return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz",
    )
    parser.add_argument("--total-timesteps", type=int, default=200_000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--cup-jitter", type=float, default=0.005)
    parser.add_argument("--randomize-cup-mass", action="store_true")
    parser.add_argument("--hand-cup-friction", type=float, default=0.94)
    parser.add_argument("--randomize-hand-cup-friction", action="store_true")
    parser.add_argument("--friction-low", type=float, default=0.80)
    parser.add_argument("--friction-high", type=float, default=0.94)
    parser.add_argument("--residual-limit-rad", type=float, default=0.06)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--initial-log-std", type=float, default=-1.5)
    parser.add_argument("--max-contact-penetration", type=float, default=0.006)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.total_timesteps < 1 or args.num_envs < 1:
        raise ValueError("total timesteps and num envs must be positive")
    output = args.output
    if output is None:
        output = PROJECT_ROOT / "logs/mujoco_recovery" / datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S"
        )
    output = output.expanduser()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    def make_one(index: int):
        def construct():
            return Monitor(
                G1MujocoRecoveryEnv(
                    plan_path=args.plan,
                    cup_jitter_m=args.cup_jitter,
                    randomize_cup_mass=args.randomize_cup_mass,
                    hand_cup_friction=args.hand_cup_friction,
                    randomize_hand_cup_friction=(
                        args.randomize_hand_cup_friction
                    ),
                    hand_cup_friction_range=(
                        args.friction_low,
                        args.friction_high,
                    ),
                    residual_limit_rad=args.residual_limit_rad,
                    max_contact_penetration_m=args.max_contact_penetration,
                    seed=args.seed + 1009 * index,
                )
            )

        return construct

    env = DummyVecEnv([make_one(index) for index in range(args.num_envs)])
    rollout_size = 1024 * args.num_envs
    batch_size = next(
        size
        for size in (1024, 512, 256, 128, 64, 32)
        if size <= rollout_size and rollout_size % size == 0
    )
    config = {
        "method": "dmp-ik-bounded-contact-feedback-ppo",
        "plan": str(args.plan.expanduser().resolve()),
        "total_timesteps": args.total_timesteps,
        "num_envs": args.num_envs,
        "seed": args.seed,
        "cup_jitter_m": args.cup_jitter,
        "randomize_cup_mass": args.randomize_cup_mass,
        "hand_cup_friction": args.hand_cup_friction,
        "randomize_hand_cup_friction": args.randomize_hand_cup_friction,
        "hand_cup_friction_range": [args.friction_low, args.friction_high],
        "cup_masses_kg": [0.1547, 0.4491],
        "residual_limit_rad": args.residual_limit_rad,
        "max_contact_penetration_m": args.max_contact_penetration,
        "checkpoint": (
            str(args.checkpoint.expanduser().resolve()) if args.checkpoint else None
        ),
        "policy_hz": 20.0,
        "physics_hz": 120.0,
        "observation_size": int(env.observation_space.shape[0]),
        "action_size": int(env.action_space.shape[0]),
        "ppo": {
            "learning_rate": args.learning_rate,
            "n_steps": 1024,
            "batch_size": batch_size,
            "n_epochs": 5,
            "gamma": 0.995,
            "gae_lambda": 0.98,
            "clip_range": 0.15,
            "initial_log_std": args.initial_log_std,
        },
        "deployment_approved": False,
    }
    (output / "training_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if args.checkpoint is None:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=1024,
            batch_size=batch_size,
            n_epochs=5,
            gamma=0.995,
            gae_lambda=0.98,
            clip_range=0.15,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={
                "net_arch": [256, 256],
                "log_std_init": args.initial_log_std,
            },
            tensorboard_log=str(output),
            device=args.device,
            seed=args.seed,
            verbose=1,
        )
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
    else:
        model = PPO.load(args.checkpoint, env=env, device=args.device)
        if model.observation_space.shape != (62,) or model.action_space.shape != (14,):
            raise ValueError("checkpoint does not match the recovery policy contract")
        model.learning_rate = args.learning_rate
        model.lr_schedule = lambda _: args.learning_rate
        model.tensorboard_log = str(output)
        with torch.no_grad():
            model.policy.log_std.fill_(args.initial_log_std)
    checkpoint = CheckpointCallback(
        save_freq=max(50_000 // args.num_envs, 1),
        save_path=str(output),
        name_prefix="model",
    )
    print(
        f"Training MuJoCo recovery PPO for {args.total_timesteps} steps with "
        f"{args.num_envs} environments; jitter={args.cup_jitter:.4f} m, "
        f"mass_randomization={args.randomize_cup_mass}, "
        f"friction_randomization={args.randomize_hand_cup_friction}"
        f"[{args.friction_low:.2f},{args.friction_high:.2f}]",
        flush=True,
    )
    model.learn(
        total_timesteps=args.total_timesteps,
        reset_num_timesteps=args.checkpoint is None,
        callback=[checkpoint, RecoveryProgressCallback()],
        progress_bar=True,
    )
    destination = output / "model"
    model.save(destination)
    print(f"FINAL_MODEL={destination}.zip")
    env.close()


if __name__ == "__main__":
    main()
