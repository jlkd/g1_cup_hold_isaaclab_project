#!/usr/bin/env python3
"""Replay the verified DMP-IK arm plan in an independent MuJoCo model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sim2sim.mujoco_replay import MujocoReplayConfig, run_replay  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz",
    )
    parser.add_argument(
        "--hand-collision-model",
        choices=("mesh", "mesh-plus-proxy", "proxy", "proxy-only"),
        default="mesh",
    )
    parser.add_argument(
        "--residual-json",
        type=Path,
        default=None,
        help="joint-name to bounded phase-residual radians mapping",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf",
    )
    parser.add_argument("--cup-mass", choices=("empty", "filled"), default="empty")
    parser.add_argument("--table-clearance", type=float, default=0.28)
    parser.add_argument("--cup-x", type=float, default=0.430)
    parser.add_argument("--cup-y", type=float, default=0.0275)
    parser.add_argument("--cup-jitter", type=float, default=0.0005)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--friction-scale", type=float, default=1.0)
    parser.add_argument(
        "--hand-cup-friction",
        type=float,
        default=None,
        help="explicit rubber-hand/PMMA cup sliding coefficient only",
    )
    parser.add_argument("--actuator-strength-scale", type=float, default=1.0)
    parser.add_argument("--actuator-damping-scale", type=float, default=1.0)
    parser.add_argument("--control-delay-ms", type=float, default=0.0)
    parser.add_argument("--contact-time-constant-ms", type=float, default=20.0)
    parser.add_argument(
        "--motion-time-scale",
        type=float,
        default=1.0,
        help="1.5 runs the same geometric plan 50%% slower",
    )
    parser.add_argument("--timestep", type=float, default=1.0 / 120.0)
    parser.add_argument("--viz", choices=("none", "viewer"), default="none")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--isaac-report", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/sim2sim/mujoco_dmp_nominal.json",
    )
    parser.add_argument("--trace", type=Path, default=None)
    parser.add_argument("--export-model", type=Path, default=None)
    args = parser.parse_args()
    mass = 0.1547 if args.cup_mass == "empty" else 0.4491
    residual: tuple[float, ...] = ()
    if args.residual_json is not None:
        from hybrid_control import AbsoluteJointTargetPlan

        plan = AbsoluteJointTargetPlan.load(args.plan)
        mapping = json.loads(args.residual_json.read_text(encoding="utf-8"))
        unknown = sorted(set(mapping) - set(plan.joint_names))
        if unknown:
            raise ValueError(f"unknown residual joints: {unknown}")
        residual = tuple(float(mapping.get(name, 0.0)) for name in plan.joint_names)
    report = run_replay(
        MujocoReplayConfig(
            plan_path=args.plan,
            urdf_path=args.urdf,
            cup_mass_kg=mass,
            cup_variant=args.cup_mass,
            table_clearance_m=args.table_clearance,
            cup_x_m=args.cup_x,
            cup_y_m=args.cup_y,
            cup_jitter_m=args.cup_jitter,
            episodes=args.episodes,
            seed=args.seed,
            timestep_s=args.timestep,
            actuator_strength_scale=args.actuator_strength_scale,
            actuator_damping_scale=args.actuator_damping_scale,
            friction_scale=args.friction_scale,
            hand_cup_friction=args.hand_cup_friction,
            control_delay_s=args.control_delay_ms / 1000.0,
            contact_time_constant_s=args.contact_time_constant_ms / 1000.0,
            motion_time_scale=args.motion_time_scale,
            phase_residual_rad=residual,
            hand_collision_model=args.hand_collision_model,
            realtime=args.realtime,
            visualize=args.viz == "viewer",
            isaac_report_path=args.isaac_report,
            output_path=args.output,
            trace_path=args.trace,
            export_model_path=args.export_model,
        )
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
