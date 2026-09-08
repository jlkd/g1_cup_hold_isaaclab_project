#!/usr/bin/env python3
"""Train residual PPO around the phase-aligned real G1 arm prior."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--total_timesteps", type=int, default=1_000_000)
parser.add_argument("--learning_rate", type=float, default=5.0e-5)
parser.add_argument("--seed", type=int, default=73)
parser.add_argument("--output", type=Path, default=None)
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument(
    "--table_clearance_min",
    type=float,
    default=0.28,
    help="minimum waist-to-table near-edge distance in metres",
)
parser.add_argument(
    "--table_clearance_max",
    type=float,
    default=0.28,
    help="maximum waist-to-table near-edge distance in metres",
)
parser.add_argument(
    "--cup_jitter",
    type=float,
    default=0.0005,
    help="uniform planar cup-position jitter in metres",
)
parser.add_argument(
    "--initial_log_std",
    type=float,
    default=-3.5,
    help="initial PPO Gaussian log standard deviation",
)
parser.add_argument(
    "--no_zero_init_actor",
    action="store_false",
    dest="zero_init_actor",
    help="do not initialize the residual-policy mean at exactly zero",
)
parser.set_defaults(zero_init_actor=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

import g1_cup_hold_isaaclab  # noqa: F401, E402
from g1_cup_hold_isaaclab.tasks.g1_cup_expert_env_cfg import (  # noqa: E402
    G1CupExpertEnvCfg,
)
from isaaclab_rl.sb3 import Sb3VecEnvWrapper  # noqa: E402


TASK = "Isaac-G1-Cup-Expert-Reach-Direct-v0"


class ProgressCallback(BaseCallback):
    def __init__(self, interval: int = 50_000):
        super().__init__()
        self.interval = interval
        self._next = interval
        self._success_rates: list[float] = []

    def _on_training_start(self) -> None:
        # Resumed SB3 runs retain their previous timestep count.  Start the
        # progress threshold after that count instead of printing repeatedly on
        # the first few environment steps.
        self._next = (self.num_timesteps // self.interval + 1) * self.interval

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", ()):
            if not isinstance(info, dict):
                continue
            # With fast_variant=False, Isaac Lab's SB3 wrapper keeps ``log``
            # as None and copies reset metrics into the terminal episode.
            episode = info.get("episode")
            if isinstance(episode, dict) and "Metrics/success_rate" in episode:
                self._success_rates.append(float(episode["Metrics/success_rate"]))
        if self.num_timesteps < self._next:
            return True
        mean_return = 0.0
        if self.model.ep_info_buffer:
            mean_return = sum(item["r"] for item in self.model.ep_info_buffer) / len(
                self.model.ep_info_buffer
            )
        success_text = "unavailable"
        if self._success_rates:
            success_text = f"{sum(self._success_rates) / len(self._success_rates):.3f}"
        print(
            f"TRAIN timesteps={self.num_timesteps} recent_mean_return={mean_return:.3f} "
            f"reset_success_rate={success_text}",
            flush=True,
        )
        self._success_rates.clear()
        self._next += self.interval
        return True


def main() -> None:
    run_dir = args.output
    if run_dir is None:
        run_dir = PROJECT_ROOT / "logs/expert_reach_ppo" / datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S"
        )
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = G1CupExpertEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    if not 0.20 <= args.table_clearance_min <= args.table_clearance_max <= 0.40:
        raise ValueError("Expected 0.20 <= clearance_min <= clearance_max <= 0.40 m")
    if not 0.0 <= args.cup_jitter <= 0.03:
        raise ValueError("Expected cup_jitter in [0, 0.03] m")
    cfg.table_near_edge_min_m = args.table_clearance_min
    cfg.table_near_edge_max_m = args.table_clearance_max
    cfg.cup_xy_jitter_m = args.cup_jitter
    rollout_size = 1152 * args.num_envs
    batch_size = next(
        size
        for size in (4096, 2048, 1024, 512, 384, 256, 128, 64, 32)
        if size <= rollout_size and rollout_size % size == 0
    )
    (run_dir / "training_config.json").write_text(
        json.dumps(
            {
                "task": TASK,
                "task_stage": "reach_bilateral_hold_lift_stable_putback",
                "expert_prior": cfg.prior_path,
                "table_clearance_m": [
                    args.table_clearance_min,
                    args.table_clearance_max,
                ],
                "cup_xy_jitter_m": args.cup_jitter,
                "cup_mass_kg": 0.1547,
                "seed": args.seed,
                "num_envs": args.num_envs,
                "total_timesteps": args.total_timesteps,
                "learning_rate": args.learning_rate,
                "initial_log_std": args.initial_log_std,
                "zero_init_actor": args.zero_init_actor,
                "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                "ppo": {
                    "n_steps": 1152,
                    "batch_size": batch_size,
                    "n_epochs": 3,
                    "gamma": 0.999,
                    "gae_lambda": 0.98,
                    "clip_range": 0.05,
                    "target_kl": 0.003,
                    "ent_coef": 0.0,
                },
                "important_limitation": (
                    "Success is stable put-back while bilaterally holding; "
                    "independent release is not trained in this stage."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    gym_env = gym.make(TASK, cfg=cfg)
    env = Sb3VecEnvWrapper(gym_env, fast_variant=False)

    if args.checkpoint is None:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=1152,
            batch_size=batch_size,
            n_epochs=3,
            gamma=0.999,
            gae_lambda=0.98,
            clip_range=0.05,
            target_kl=0.003,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={
                "net_arch": [256, 256],
                "log_std_init": args.initial_log_std,
            },
            tensorboard_log=str(run_dir),
            device=args.device,
            seed=args.seed,
            verbose=1,
        )
        if args.zero_init_actor:
            # The real demonstration prior already completes the nominal task.
            # Start PPO as a true residual (mean action == 0) so the first
            # rollout does not destroy that behavior before learning begins.
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.zero_()
    else:
        model = PPO.load(args.checkpoint, env=env, device=args.device)
        if model.action_space.shape != (14,) or model.observation_space.shape != (71,):
            raise ValueError(
                "Checkpoint does not match the expert 71-observation/14-action contract"
            )
        model.learning_rate = args.learning_rate
        model.lr_schedule = lambda _: args.learning_rate
        model.tensorboard_log = str(run_dir)
        # A resumed residual policy should use the exploration scale requested
        # for the new curriculum stage.  PPO.load() otherwise silently keeps
        # the old checkpoint's log standard deviation, even though the CLI and
        # run manifest report a different value.
        with torch.no_grad():
            model.policy.log_std.fill_(args.initial_log_std)

    checkpoint = CheckpointCallback(
        save_freq=max(100_000 // args.num_envs, 1),
        save_path=str(run_dir),
        name_prefix="model",
    )
    print(
        f"Training expert-prior G1 reach/hold/put-back for {args.total_timesteps} "
        f"steps with {args.num_envs} environments on {args.device}; "
        f"clearance=[{args.table_clearance_min:.3f},"
        f"{args.table_clearance_max:.3f}] m, jitter={args.cup_jitter:.3f} m"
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
    try:
        main()
    finally:
        simulation_app.close()
