#!/usr/bin/env python3
"""Build a verified absolute-joint plan from the cup-conditioned DMP.

This is an offline planner.  It writes an NPZ file for Isaac evaluation and
does not import the Unitree SDK or publish robot commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_control import (  # noqa: E402
    CupConditionedCartesianDMP,
    DualArmIKPlanner,
    IKUnreachableError,
    SceneSpec,
)


DEFAULT_CUP_CENTER_M = (0.430, 0.0275, 0.1175)


class SceneInputRejectedError(ValueError):
    """Raised before IK when a scene fails the manipulation contract."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prior",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/expert_reach_prior.json",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf",
    )
    parser.add_argument(
        "--scene-json",
        type=Path,
        default=None,
        help=(
            "versioned hybrid_control.SceneSpec JSON; its measured lid point "
            "is validated and converted to an upright cup center"
        ),
    )
    parser.add_argument(
        "--cup-x",
        type=float,
        default=None,
        help=f"manual cup-center X (default: {DEFAULT_CUP_CENTER_M[0]:.4f})",
    )
    parser.add_argument(
        "--cup-y",
        type=float,
        default=None,
        help=f"manual cup-center Y (default: {DEFAULT_CUP_CENTER_M[1]:.4f})",
    )
    parser.add_argument(
        "--cup-z",
        type=float,
        default=None,
        help=f"manual cup-center Z (default: {DEFAULT_CUP_CENTER_M[2]:.4f})",
    )
    parser.add_argument("--samples", type=int, default=241)
    parser.add_argument("--max-hand-error", type=float, default=0.010)
    parser.add_argument(
        "--orientation-weight",
        type=float,
        default=0.12,
        help="IK hand-orientation residual weight (default: 0.12)",
    )
    parser.add_argument(
        "--continuity-weight",
        type=float,
        default=0.02,
        help="IK previous-sample posture residual weight (default: 0.02)",
    )
    parser.add_argument(
        "--reference-weight",
        type=float,
        default=0.004,
        help="IK expert-posture residual weight (default: 0.004)",
    )
    parser.add_argument(
        "--max-joint-step",
        type=float,
        default=None,
        help="optional hard per-sample joint-step bound in radians",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.scene_json is not None and any(
        value is not None for value in (args.cup_x, args.cup_y, args.cup_z)
    ):
        parser.error(
            "--scene-json cannot be combined with --cup-x, --cup-y, or --cup-z"
        )
    return args


def resolve_cup_input(
    args: argparse.Namespace,
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Resolve one unambiguous cup center and its machine-readable provenance.

    Manual coordinates retain the original partial-override behavior.  A
    SceneSpec path is stricter: the scene must pass its complete manipulation
    validation contract and only the center geometrically derived from its
    measured upper-lid point may enter the Cartesian DMP.
    """

    manual_values = (args.cup_x, args.cup_y, args.cup_z)
    if args.scene_json is not None and any(value is not None for value in manual_values):
        raise ValueError(
            "--scene-json cannot be combined with --cup-x, --cup-y, or --cup-z"
        )

    if args.scene_json is None:
        cup = tuple(
            default if value is None else float(value)
            for value, default in zip(
                manual_values, DEFAULT_CUP_CENTER_M, strict=True
            )
        )
        return cup, {
            "input_mode": "manual_cup_center",
            "cup_center_base_stabilized_m": list(cup),
            "default_center_components_used": [
                axis
                for axis, value in zip(("x", "y", "z"), manual_values, strict=True)
                if value is None
            ],
        }

    scene_path = args.scene_json.expanduser().resolve()
    if not scene_path.is_file():
        raise SceneInputRejectedError(
            f"SceneSpec file does not exist: {scene_path}. "
            "Do not copy the documentation placeholder '/path/to/scene_spec.json'. "
            "Use real exported SceneSpec data, or use --cup-x/--cup-y/--cup-z "
            "for the simulation-only nominal plan."
        )
    scene_bytes = scene_path.read_bytes()
    scene = SceneSpec(**json.loads(scene_bytes.decode("utf-8")))
    validation = scene.validate_for_manipulation()
    provenance: dict[str, Any] = {
        "input_mode": "scene_spec",
        "scene_json_path": str(scene_path),
        "scene_json_sha256": hashlib.sha256(scene_bytes).hexdigest(),
        "scene_schema_version": scene.schema_version,
        "scene_frame": scene.frame,
        "scene_timestamp_unix_s": scene.timestamp_unix_s,
        "scene_source": scene.source,
        "scene_observed": scene.scene_observed,
        "calibration_id": scene.calibration_id,
        "cup_lid_base_stabilized_m": list(scene.cup_lid_xyz_m),
        "cup_center_base_stabilized_m": list(validation.cup_center_xyz_m),
        "cup_center_derivation": "upright_lid_minus_half_cup_height",
        "cup_height_m": scene.cup_height_m,
        "cup_upright_assumed": scene.cup_upright_assumed,
        "validation": {
            "valid": validation.valid,
            "reasons": list(validation.reasons),
            "required_forward_reposition_m": (
                validation.required_forward_reposition_m
            ),
        },
        "quality": {
            "yolo_confidence": scene.yolo_confidence,
            "depth_inlier_ratio": scene.depth_inlier_ratio,
            "depth_age_s": scene.depth_age_s,
            "waist_age_s": scene.waist_age_s,
            "xyz_std_m": list(scene.xyz_std_m),
        },
    }
    if not validation.valid:
        reasons = ", ".join(validation.reasons)
        raise SceneInputRejectedError(
            "SceneSpec rejected before DMP/IK: "
            f"{reasons}; required_forward_reposition_m="
            f"{validation.required_forward_reposition_m:+.4f}"
        )
    return validation.cup_center_xyz_m, provenance


def main() -> None:
    args = parse_args()
    if args.samples < 21:
        raise ValueError("--samples must be at least 21")
    if args.orientation_weight <= 0.0 or args.continuity_weight <= 0.0:
        raise ValueError("IK orientation and continuity weights must be positive")
    if args.reference_weight < 0.0:
        raise ValueError("IK reference weight must be non-negative")
    if args.max_joint_step is not None and args.max_joint_step <= 0.0:
        raise ValueError("--max-joint-step must be positive")
    try:
        cup, input_provenance = resolve_cup_input(args)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise SystemExit(f"Cup/scene input rejected: {error}") from error
    dmp = CupConditionedCartesianDMP.from_expert_prior(args.prior)
    cartesian = dmp.sample(cup, samples=args.samples)
    planner = DualArmIKPlanner.from_urdf(
        args.urdf,
        expert_prior_path=args.prior,
        orientation_weight=args.orientation_weight,
        continuity_weight=args.continuity_weight,
        reference_weight=args.reference_weight,
    )
    try:
        plan = planner.plan(
            cartesian,
            position_abort_threshold_m=args.max_hand_error,
            maximum_joint_step_rad=args.max_joint_step,
        )
    except IKUnreachableError as error:
        print(json.dumps(error.report.to_dict(), indent=2, sort_keys=True))
        raise SystemExit(
            "DMP-IK plan rejected. Reposition the base/cup; no plan was written."
        ) from error
    output = plan.save_npz(
        args.output,
        metadata={
            "method": "cup_conditioned_dmp_fixed_waist_ik",
            "cup_center_base_stabilized_m": list(cup),
            "input_provenance": input_provenance,
            "ik_parameters": {
                "orientation_weight": args.orientation_weight,
                "continuity_weight": args.continuity_weight,
                "reference_weight": args.reference_weight,
                "maximum_joint_step_rad": args.max_joint_step,
            },
            "robot_command_capable": False,
            "deployment_approved": False,
        },
    )
    report = {
        "plan": str(output),
        "cup_center_base_stabilized_m": list(cup),
        "input_provenance": input_provenance,
        "samples": args.samples,
        "duration_s": float(plan.time_s[-1]),
        "ik_parameters": {
            "orientation_weight": args.orientation_weight,
            "continuity_weight": args.continuity_weight,
            "reference_weight": args.reference_weight,
            "maximum_joint_step_rad": args.max_joint_step,
        },
        "reachability": plan.report.to_dict(),
        "robot_command_capable": False,
        "deployment_approved": False,
    }
    report_path = args.report or args.output.with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
