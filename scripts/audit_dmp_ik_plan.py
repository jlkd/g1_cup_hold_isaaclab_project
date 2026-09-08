#!/usr/bin/env python3
"""Audit an absolute DMP-IK plan before cross-engine physics replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sim2sim.plan_audit import AuditThresholds, audit_plan, write_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/sim2sim/dmp_ik_plan_audit.json",
    )
    parser.add_argument("--max-joint-step", type=float, default=0.35)
    parser.add_argument("--max-velocity-fraction", type=float, default=1.0)
    parser.add_argument("--max-acceleration", type=float, default=None)
    args = parser.parse_args()
    report = audit_plan(
        args.plan,
        args.urdf,
        thresholds=AuditThresholds(
            max_joint_step_rad=args.max_joint_step,
            max_velocity_fraction=args.max_velocity_fraction,
            max_acceleration_rad_s2=args.max_acceleration,
        ),
    )
    output = write_report(report, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Wrote {output}")
    if not report["kinematic_gate_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
