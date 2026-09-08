#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a fresh SB3 PPO residual policy for G1 bilateral cup holding."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--total_timesteps", type=int, default=300_000)
parser.add_argument("--learning_rate", type=float, default=3.0e-4)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, default=None)
parser.add_argument("--checkpoint", type=Path, default=None, help="Resume a compatible G1 policy.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

import g1_cup_hold_isaaclab  # noqa: F401, E402
from g1_cup_hold_isaaclab.tasks.g1_cup_hold_env_cfg import G1CupHoldEnvCfg  # noqa: E402
from isaaclab_rl.sb3 import Sb3VecEnvWrapper  # noqa: E402


TASK = "Isaac-G1-Cup-Hold-Residual-Direct-v0"


class ProgressCallback(BaseCallback):
    """Print compact training progress for terminal-only runs."""

    def __init__(self, interval: int = 25_000):
        super().__init__()
        self.interval = interval
        self._next = interval

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        mean_return = 0.0
        if self.model.ep_info_buffer:
            mean_return = sum(item["r"] for item in self.model.ep_info_buffer) / len(self.model.ep_info_buffer)
        print(
            f"TRAIN timesteps={self.num_timesteps} recent_mean_return={mean_return:.3f}",
            flush=True,
        )
        self._next += self.interval
        return True


def main() -> None:
    """Create the environment and optimize the policy."""
    run_dir = args.output
    if run_dir is None:
        run_dir = PROJECT_ROOT / "logs/sb3_ppo" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = G1CupHoldEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    gym_env = gym.make(TASK, cfg=cfg)
    env = Sb3VecEnvWrapper(gym_env, fast_variant=False)

    if args.checkpoint is None:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=128,
            batch_size=512,
            n_epochs=5,
            gamma=0.985,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.002,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": [256, 256], "log_std_init": -2.0},
            tensorboard_log=str(run_dir),
            device=args.device,
            seed=args.seed,
            verbose=1,
        )
    else:
        model = PPO.load(args.checkpoint, env=env, device=args.device)
        model.learning_rate = args.learning_rate
        model.lr_schedule = lambda _: args.learning_rate
        model.tensorboard_log = str(run_dir)

    checkpoint = CheckpointCallback(
        save_freq=max(50_000 // args.num_envs, 1),
        save_path=str(run_dir),
        name_prefix="model",
    )
    print(
        f"Training G1 cup hold for {args.total_timesteps} steps with "
        f"{args.num_envs} environments on {args.device}"
    )
    model.learn(
        total_timesteps=args.total_timesteps,
        reset_num_timesteps=args.checkpoint is None,
        callback=[checkpoint, ProgressCallback()],
        progress_bar=True,
    )
    final_path = run_dir / "model"
    model.save(final_path)
    print(f"FINAL_MODEL={final_path}.zip")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
