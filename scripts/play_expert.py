#!/usr/bin/env python3
"""Evaluate the real-demonstration-prior G1 reach/hold/put-back task."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument("--zero_residual", action="store_true")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--seed", type=int, default=73)
parser.add_argument("--realtime", action="store_true")
parser.add_argument("--diagnostics", action="store_true")
parser.add_argument("--diagnostic_interval", type=int, default=120)
parser.add_argument(
    "--table_clearance",
    type=float,
    default=None,
    help="fix the waist-to-table near-edge distance for controlled evaluation",
)
parser.add_argument(
    "--cup_jitter",
    type=float,
    default=None,
    help="override planar cup jitter in metres",
)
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
from g1_cup_hold_isaaclab.tasks.g1_cup_expert_env_cfg import (  # noqa: E402
    G1CupExpertEnvCfg,
)


TASK = "Isaac-G1-Cup-Expert-Reach-Direct-v0"


def main() -> None:
    cfg = G1CupExpertEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    if args.table_clearance is not None:
        cfg.table_near_edge_min_m = args.table_clearance
        cfg.table_near_edge_max_m = args.table_clearance
    if args.cup_jitter is not None:
        cfg.cup_xy_jitter_m = args.cup_jitter
    env = gym.make(TASK, cfg=cfg)
    observations, _ = env.reset()
    task = env.unwrapped
    task.sim.set_camera_view((1.35, -1.20, 1.35), (0.42, 0.02, 0.88))
    if args.diagnostics:
        values = task._intermediates()
        table_pos = task._table.data.root_pos_w.torch - task.scene.env_origins
        print(
            "initial "
            f"cup={values['cup'][0].tolist()} "
            f"cup_start={task._cup_start_pos[0].tolist()} "
            f"table={table_pos[0].tolist()} "
            f"edge={task._table_edge[0].item():.3f}"
        )
    model = None if args.zero_residual else PPO.load(args.checkpoint, device="cpu")

    completed = 0
    successes = 0
    control_step = 0
    max_lift = torch.zeros(args.num_envs, device=task.device)
    while simulation_app.is_running() and completed < args.episodes:
        start = time.perf_counter()
        if model is None:
            actions = torch.zeros((args.num_envs, 14), device=task.device)
        else:
            numpy_actions, _ = model.predict(
                observations["policy"].detach().cpu().numpy(), deterministic=True
            )
            actions = torch.as_tensor(
                numpy_actions, device=task.device, dtype=torch.float32
            )
        observations, _, terminated, truncated, info = env.step(actions)
        control_step += 1
        values = task._intermediates()
        max_lift = torch.maximum(max_lift, values["lift"])
        if args.diagnostics and control_step % args.diagnostic_interval == 0:
            left_force, right_force = task._contact_forces()
            left_load, right_load = task._actuator_load_proxies()
            table_pos = task._table.data.root_pos_w.torch - task.scene.env_origins
            q_error = (
                task._robot.data.joint_pos.torch[:, task._joint_ids]
                - task._baseline
            )
            print(
                f"step={control_step} time={task._elapsed_s()[0].item():.2f}s "
                f"cup={values['cup'][0].tolist()} lift={values['lift'][0].item():.3f} "
                f"cup_contact=({left_force[0].item():.2f},{right_force[0].item():.2f}) "
                f"joint_load=({left_load[0].item():.2f},{right_load[0].item():.2f}) "
                f"upright={values['upright'][0].item():.3f} "
                f"left_rel={values['left_relative'][0].tolist()} "
                f"right_rel={values['right_relative'][0].tolist()} "
                f"qerr_rms={torch.sqrt(torch.mean(q_error[0] ** 2)).item():.4f} "
                f"action_rms={torch.sqrt(torch.mean(actions[0] ** 2)).item():.4f} "
                f"action_max={actions[0].abs().max().item():.4f} "
                f"table={table_pos[0].tolist()} edge={task._table_edge[0].item():.3f}"
            )
        finished = terminated | truncated
        if torch.any(finished):
            count = int(finished.sum().item())
            completed += count
            log = info.get("log", {}) if isinstance(info, dict) else {}
            success_rate = float(log.get("Metrics/success_rate", 0.0))
            episode_successes = int(round(success_rate * count))
            successes += episode_successes
            print(
                f"episodes={completed} success_batch={episode_successes}/{count} "
                "criterion=stable_putback_while_held "
                f"max_lift_m={max_lift[finished].mean().item():.4f} "
                f"telemetry_success_rate={success_rate:.3f} "
                f"bilateral_once_rate="
                f"{float(log.get('Metrics/bilateral_once_rate', 0.0)):.3f} "
                f"lifted_once_rate="
                f"{float(log.get('Metrics/lifted_once_rate', 0.0)):.3f} "
                f"final_upright={float(log.get('Metrics/final_upright', 0.0)):.3f} "
                "final_xyz_error=("
                f"{float(log.get('Metrics/final_x_error_m', 0.0)):.4f},"
                f"{float(log.get('Metrics/final_y_error_m', 0.0)):.4f},"
                f"{float(log.get('Metrics/final_z_error_m', 0.0)):.4f})"
            )
            max_lift[finished] = 0.0
        if args.realtime:
            time.sleep(max(0.0, task.step_dt - (time.perf_counter() - start)))
    print(
        f"RESULT checkpoint={args.checkpoint if model is not None else 'zero_residual'} "
        f"episodes={completed} successes={successes}"
    )
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
