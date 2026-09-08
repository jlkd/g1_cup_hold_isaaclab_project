#!/usr/bin/env python3
"""Evaluate expert-prior, DMP-IK, BC, or DAgger absolute arm targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from isaaclab.app import AppLauncher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "source/g1_cup_hold_isaaclab"
MODULE_ROOT = PACKAGE_ROOT / "g1_cup_hold_isaaclab"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(MODULE_ROOT))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--method",
    choices=("expert-prior", "dmp-ik", "bc", "dagger"),
    default="expert-prior",
)
parser.add_argument("--plan", type=Path, help="DMP-IK absolute joint-plan NPZ")
parser.add_argument("--policy", type=str, help="BC path or DAgger policy spec")
parser.add_argument(
    "--reference_plan",
    type=Path,
    default=None,
    help=(
        "optional verified DMP-IK plan used as a safety reference for BC/DAgger"
    ),
)
parser.add_argument(
    "--learned_blend",
    type=float,
    default=1.0,
    help="fraction of the bounded learned correction applied to the reference plan",
)
parser.add_argument(
    "--max_reference_residual_rad",
    type=float,
    default=0.04,
    help="per-joint BC/DAgger correction limit when --reference_plan is used",
)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--seed", type=int, default=73)
parser.add_argument("--realtime", action="store_true")
parser.add_argument("--diagnostics", action="store_true")
parser.add_argument("--diagnostic_interval", type=int, default=120)
parser.add_argument("--policy_hz", type=float, default=20.0)
parser.add_argument(
    "--scene_features",
    choices=("historic-unobserved", "sim-observed"),
    default="historic-unobserved",
    help=(
        "BC v1 was trained with historic-unobserved; use sim-observed only "
        "for a model trained with synchronized/simulator scene rows"
    ),
)
parser.add_argument(
    "--max_policy_delta_rad",
    type=float,
    default=0.20,
    help="clip each BC/DAgger 100 ms joint delta before q+delta conversion",
)
parser.add_argument("--table_clearance", type=float, default=0.28)
parser.add_argument("--cup_x", type=float, default=None)
parser.add_argument("--cup_y", type=float, default=0.0275)
parser.add_argument("--cup_jitter", type=float, default=0.0)
parser.add_argument(
    "--cup-mass",
    choices=("empty", "filled"),
    default="empty",
    help=(
        "measured cup inertial variant: empty=0.1547 kg or "
        "filled=0.4491 kg"
    ),
)
parser.add_argument("--output", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.method == "dmp-ik" and args.plan is None:
    parser.error("--method dmp-ik requires --plan")
if args.method in ("bc", "dagger") and not args.policy:
    parser.error(f"--method {args.method} requires --policy")
if args.num_envs <= 0 or args.episodes <= 0:
    parser.error("--num_envs and --episodes must be positive")
if args.policy_hz <= 0.0 or args.max_policy_delta_rad <= 0.0:
    parser.error("--policy_hz and --max_policy_delta_rad must be positive")
if not 0.0 <= args.learned_blend <= 1.0:
    parser.error("--learned_blend must be in [0,1]")
if args.max_reference_residual_rad <= 0.0:
    parser.error("--max_reference_residual_rad must be positive")
if args.reference_plan is not None and args.method not in ("bc", "dagger"):
    parser.error("--reference_plan is only valid for BC/DAgger")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import g1_cup_hold_isaaclab  # noqa: F401, E402
from g1_cup_hold_isaaclab.learning.bc_dataset import (  # noqa: E402
    PHASE_NAMES,
    compose_observation,
)
from g1_cup_hold_isaaclab.learning.bc_policy import BCPolicy  # noqa: E402
from g1_cup_hold_isaaclab.tasks.g1_cup_hybrid_eval_env_cfg import (  # noqa: E402
    G1CupHybridEvalEnvCfg,
    configure_cup_variant,
)
from hybrid_control.joint_target_plan import AbsoluteJointTargetPlan  # noqa: E402
from hybrid_learning.policies import load_policy, predict_batch  # noqa: E402


TASK = "Isaac-G1-Cup-Hybrid-Eval-Direct-v0"
CUP_HEIGHT_M = 0.225


def phase_coordinates(task) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    elapsed = task._elapsed_s().detach().cpu().numpy()
    boundaries = task._timeline_s.detach().cpu().numpy()
    phase = np.searchsorted(boundaries[1:], elapsed, side="right")
    phase = np.clip(phase, 0, len(PHASE_NAMES) - 1)
    start = boundaries[phase]
    stop = boundaries[phase + 1]
    progress = np.clip((elapsed - start) / (stop - start), 0.0, 1.0)
    task_progress = np.clip(elapsed / boundaries[-1], 0.0, 1.0)
    return phase, progress, task_progress


def bc_observations(
    task, previous_delta: np.ndarray, cup_mass_kg: float
) -> np.ndarray:
    q = task._robot.data.joint_pos.torch[:, task._joint_ids].detach().cpu().numpy()
    dq = task._robot.data.joint_vel.torch[:, task._joint_ids].detach().cpu().numpy()
    origins = task.scene.env_origins
    pelvis = task._robot.data.root_pos_w.torch - origins
    cup_center = task._cup_pos() - pelvis
    simulated_center = cup_center.detach().cpu().numpy()
    simulated_lid = simulated_center.copy()
    simulated_lid[:, 2] += 0.5 * CUP_HEIGHT_M
    table = task._table.data.root_pos_w.torch - origins
    simulated_table_top = (
        table[:, 2] + 0.014 - pelvis[:, 2]
    ).detach().cpu().numpy()
    if args.scene_features == "sim-observed":
        cup_center_np = simulated_center
        cup_lid_np = simulated_lid
        table_top = simulated_table_top
        scene_pose_observed = True
        target_confidence = 1.0
        depth_valid_fraction = 1.0
    else:
        cup_lid_np = np.tile(
            np.asarray((0.478, 0.030, 0.230), dtype=np.float32),
            (task.num_envs, 1),
        )
        cup_center_np = cup_lid_np.copy()
        cup_center_np[:, 2] -= 0.5 * CUP_HEIGHT_M
        table_top = np.full(task.num_envs, 0.005, dtype=np.float32)
        scene_pose_observed = False
        target_confidence = 0.0
        depth_valid_fraction = 0.0
    phase, phase_progress, task_progress = phase_coordinates(task)
    rows = [
        compose_observation(
            q_arm_rad=q[index],
            dq_arm_rad_s=dq[index],
            cup_lid_xyz_base_stabilized_m=cup_lid_np[index],
            cup_center_xyz_base_stabilized_m=cup_center_np[index],
            table_top_z_base_stabilized_m=float(table_top[index]),
            cup_mass_kg=cup_mass_kg,
            scene_pose_observed=scene_pose_observed,
            target_confidence=target_confidence,
            depth_age_s=0.0,
            depth_valid_fraction=depth_valid_fraction,
            phase_id=int(phase[index]),
            phase_progress=float(phase_progress[index]),
            task_progress=float(task_progress[index]),
            previous_action=previous_delta[index],
        )
        for index in range(task.num_envs)
    ]
    return np.stack(rows)


def load_action_source():
    if args.method == "dmp-ik":
        return AbsoluteJointTargetPlan.load(args.plan)
    if args.method == "bc":
        return BCPolicy.load(args.policy)
    if args.method == "dagger":
        specification = args.policy
        if ":" not in specification:
            specification = f"npz:{specification}"
        return load_policy(specification)
    return None


def main() -> None:
    cfg = G1CupHybridEvalEnvCfg()
    cup_asset_path, cup_mass_kg = configure_cup_variant(cfg, args.cup_mass)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    if not 0.20 <= args.table_clearance <= 0.40:
        raise ValueError("table clearance must be in [0.20,0.40] m")
    if not 0.0 <= args.cup_jitter <= 0.03:
        raise ValueError("cup jitter must be in [0,0.03] m")
    cfg.table_near_edge_min_m = args.table_clearance
    cfg.table_near_edge_max_m = args.table_clearance
    cfg.cup_lateral_y_m = args.cup_y
    cfg.cup_xy_jitter_m = args.cup_jitter
    if args.cup_x is not None:
        cfg.cup_from_table_near_edge_m = args.cup_x - args.table_clearance

    env = gym.make(TASK, cfg=cfg)
    observations, _ = env.reset()
    task = env.unwrapped
    task.sim.set_camera_view((1.35, -1.20, 1.35), (0.42, 0.02, 0.88))
    source = load_action_source()
    reference_plan = (
        AbsoluteJointTargetPlan.load(args.reference_plan)
        if args.reference_plan is not None
        else None
    )
    update_steps = max(1, int(round((1.0 / args.policy_hz) / task.step_dt)))
    previous_delta = np.zeros((args.num_envs, 14), dtype=np.float32)
    held_targets = (
        task._robot.data.joint_pos.torch[:, task._joint_ids]
        .detach()
        .cpu()
        .numpy()
        .copy()
    )
    completed = 0
    successes = 0
    control_step = 0
    action_samples = 0
    target_motion_square_sum = 0.0
    target_motion_max = 0.0
    clamp_count = 0
    target_count = 0
    max_lift = torch.zeros(args.num_envs, device=task.device)
    last_metrics: dict[str, float] = {}

    while simulation_app.is_running() and completed < args.episodes:
        started = time.perf_counter()
        current_q = task._robot.data.joint_pos.torch[:, task._joint_ids]
        if args.method == "expert-prior":
            targets = task._motion_prior()
        elif args.method == "dmp-ik":
            elapsed = task._elapsed_s().detach().cpu().numpy()
            target_np = source.sample(elapsed)
            targets = torch.as_tensor(
                target_np, device=task.device, dtype=torch.float32
            )
        else:
            if control_step % update_steps == 0:
                features = bc_observations(task, previous_delta, cup_mass_kg)
                predicted_delta = predict_batch(source, features)
                clipped_delta = np.clip(
                    predicted_delta,
                    -args.max_policy_delta_rad,
                    args.max_policy_delta_rad,
                )
                clamp_count += int(np.count_nonzero(clipped_delta != predicted_delta))
                target_count += int(predicted_delta.size)
                held_targets = (
                    current_q.detach().cpu().numpy() + clipped_delta
                ).astype(np.float32)
                if reference_plan is not None:
                    elapsed = task._elapsed_s().detach().cpu().numpy()
                    reference_target = reference_plan.sample(elapsed + 0.1)
                    correction = np.clip(
                        held_targets - reference_target,
                        -args.max_reference_residual_rad,
                        args.max_reference_residual_rad,
                    )
                    held_targets = (
                        reference_target + args.learned_blend * correction
                    ).astype(np.float32)
                previous_delta = clipped_delta.astype(np.float32)
            targets = torch.as_tensor(
                held_targets, device=task.device, dtype=torch.float32
            )

        target_motion = targets - current_q
        target_motion_square_sum += float(torch.square(target_motion).sum().item())
        target_motion_max = max(
            target_motion_max, float(target_motion.abs().max().item())
        )
        action_samples += int(target_motion.numel())
        observations, reward, terminated, truncated, info = env.step(targets)
        control_step += 1
        values = task._intermediates()
        max_lift = torch.maximum(max_lift, values["lift"])
        finished = terminated | truncated
        if torch.any(finished):
            count = int(finished.sum().item())
            completed += count
            log = info.get("log", {}) if isinstance(info, dict) else {}
            success_rate = float(log.get("Metrics/success_rate", 0.0))
            successes += int(round(success_rate * count))
            last_metrics = {
                "max_lift_m": float(max_lift[finished].mean().item()),
                "bilateral_once_rate": float(
                    log.get("Metrics/bilateral_once_rate", 0.0)
                ),
                "lifted_once_rate": float(
                    log.get("Metrics/lifted_once_rate", 0.0)
                ),
                "final_upright": float(log.get("Metrics/final_upright", 0.0)),
                "final_x_error_m": float(
                    log.get("Metrics/final_x_error_m", 0.0)
                ),
                "final_y_error_m": float(
                    log.get("Metrics/final_y_error_m", 0.0)
                ),
                "final_z_error_m": float(
                    log.get("Metrics/final_z_error_m", 0.0)
                ),
            }
            print(
                f"method={args.method} episodes={completed} "
                f"success_batch={int(round(success_rate * count))}/{count} "
                f"max_lift_m={last_metrics['max_lift_m']:.4f} "
                f"final_upright={last_metrics['final_upright']:.3f}"
            )
            max_lift[finished] = 0.0
            if args.method in ("bc", "dagger"):
                finished_np = finished.detach().cpu().numpy()
                current_after_reset = (
                    task._robot.data.joint_pos.torch[:, task._joint_ids]
                    .detach()
                    .cpu()
                    .numpy()
                )
                previous_delta[finished_np] = 0.0
                held_targets[finished_np] = current_after_reset[finished_np]
        if args.diagnostics and control_step % args.diagnostic_interval == 0:
            print(
                f"step={control_step} time={task._elapsed_s()[0].item():.2f}s "
                f"lift={values['lift'][0].item():.3f} "
                f"upright={values['upright'][0].item():.3f} "
                f"target_delta_max={target_motion.abs().max().item():.3f}"
            )
        if args.realtime:
            time.sleep(max(0.0, task.step_dt - (time.perf_counter() - started)))

    report = {
        "task": TASK,
        "action_contract": "absolute_arm_joint_position_target_rad",
        "method": args.method,
        "episodes": completed,
        "successes": successes,
        "success_rate": successes / max(completed, 1),
        "seed": args.seed,
        "num_envs": args.num_envs,
        "scene": {
            "table_clearance_m": args.table_clearance,
            "cup_x_m": args.cup_x,
            "cup_y_m": args.cup_y,
            "cup_jitter_m": args.cup_jitter,
            "cup_variant": args.cup_mass,
            "cup_asset_path": str(cup_asset_path),
            "cup_mass_kg": cup_mass_kg,
        },
        "target_motion_rms_rad": (
            target_motion_square_sum / max(action_samples, 1)
        ) ** 0.5,
        "target_motion_max_rad": target_motion_max,
        "policy_delta_clipped_fraction": clamp_count / max(target_count, 1),
        "scene_feature_contract": args.scene_features,
        "last_terminal_metrics": last_metrics,
        "plan": str(args.plan) if args.plan else None,
        "policy": args.policy,
        "reference_plan": (
            str(args.reference_plan) if args.reference_plan is not None else None
        ),
        "learned_blend": args.learned_blend,
        "max_reference_residual_rad": args.max_reference_residual_rad,
        "deployment_approved": False,
    }
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.expanduser().parent.mkdir(parents=True, exist_ok=True)
        args.output.expanduser().write_text(text, encoding="utf-8")
    print(text, end="")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
