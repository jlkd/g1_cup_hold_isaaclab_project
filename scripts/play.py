#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate or visualize a G1 cup-holding PPO policy."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--zero_residual", action="store_true", help="Evaluate the motion prior without PPO.")
parser.add_argument("--realtime", action="store_true")
parser.add_argument("--diagnostics", action="store_true", help="Print physical state every 30 control steps.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.zero_residual and args.checkpoint is None:
    parser.error("--checkpoint is required unless --zero_residual is selected")
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from stable_baselines3 import PPO

import g1_cup_hold_isaaclab  # noqa: F401, E402
from g1_cup_hold_isaaclab.tasks.g1_cup_hold_env_cfg import G1CupHoldEnvCfg  # noqa: E402


TASK = "Isaac-G1-Cup-Hold-Residual-Direct-v0"


def main() -> None:
    """Run deterministic episodes and report physical task metrics."""
    cfg = G1CupHoldEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    env = gym.make(TASK, cfg=cfg)
    observations, _ = env.reset()
    task = env.unwrapped
    task.sim.set_camera_view((1.45, -1.25, 1.35), (0.48, -0.08, 0.88))
    model = None if args.zero_residual else PPO.load(args.checkpoint, device="cpu")

    successes = 0
    completed = 0
    control_step = 0
    episode_max_lift = torch.zeros(args.num_envs, device=task.device)
    episode_max_bilateral_load = torch.zeros(args.num_envs, device=task.device)
    while simulation_app.is_running() and completed < args.episodes:
        step_start = time.perf_counter()
        if model is None:
            actions = torch.zeros((args.num_envs, 17), device=task.device)
        else:
            numpy_actions, _ = model.predict(
                observations["policy"].detach().cpu().numpy(),
                deterministic=True,
            )
            actions = torch.as_tensor(numpy_actions, device=task.device, dtype=torch.float32)
        observations, _, terminated, truncated, _ = env.step(actions)
        control_step += 1
        lift = task._cup_pos()[:, 2] - task.CUP_START_Z
        episode_max_lift = torch.maximum(episode_max_lift, lift)
        left_force, right_force = task._contact_forces()
        episode_max_bilateral_load = torch.maximum(
            episode_max_bilateral_load,
            torch.minimum(left_force, right_force),
        )
        if args.diagnostics and control_step % 30 == 0:
            values = task._intermediates()
            left_force, right_force = task._contact_forces()
            q_error = (
                task._robot.data.joint_pos.torch[:, task._joint_ids] - task._baseline
            ).abs()
            print(
                f"step={control_step} cup={values['cup'][0].tolist()} "
                f"left_rel={values['left_relative'][0].tolist()} "
                f"right_rel={values['right_relative'][0].tolist()} "
                f"loads_n=({left_force[0].item():.2f},{right_force[0].item():.2f}) "
                f"upright={values['upright'][0].item():.3f} "
                f"qerr_max={q_error[0].max().item():.3f} qerr_mean={q_error[0].mean().item():.3f} "
                f"root_link_z={task._robot.data.root_link_pos_w.torch[0, 2].item():.3f} "
                f"root_com_z={task._robot.data.root_com_pos_w.torch[0, 2].item():.3f}"
            )
            if control_step == 30:
                ranked = sorted(
                    zip(task._joint_names, q_error[0].tolist(), strict=True),
                    key=lambda item: item[1],
                    reverse=True,
                )
                print(f"largest_joint_errors={ranked[:6]}")
        finished = terminated | truncated
        if torch.any(finished):
            successful = terminated & (episode_max_lift >= task.SUCCESS_LIFT)
            successes += int(successful.sum().item())
            count = int(finished.sum().item())
            completed += count
            values = task._intermediates()
            print(
                f"episodes={completed} successes={successes} "
                f"max_lift_m={episode_max_lift[finished].mean().item():.4f} "
                f"max_bilateral_load_n={episode_max_bilateral_load[finished].mean().item():.2f} "
                f"cup={values['cup'][finished][0].tolist()} upright={values['upright'][finished][0].item():.3f} "
                f"control_step={control_step}"
            )
            episode_max_lift[finished] = 0.0
            episode_max_bilateral_load[finished] = 0.0
        if args.realtime:
            time.sleep(max(0.0, task.step_dt - (time.perf_counter() - step_start)))

    print(
        f"RESULT checkpoint={args.checkpoint if model is not None else 'zero_residual'} "
        f"episodes={completed} success_rate={successes / max(completed, 1):.3f}"
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
