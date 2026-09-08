"""Contact-aware offline trajectory search around an audited arm plan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from hybrid_control import AbsoluteJointTargetPlan


WRIST_JOINT_INDICES = (4, 5, 6, 11, 12, 13)
WRIST_JOINT_NAMES = tuple(
    AbsoluteJointTargetPlan.__dataclass_fields__["joint_names"].default[index]
    for index in WRIST_JOINT_INDICES
)


@dataclass(frozen=True)
class ResidualPlanResult:
    plan: AbsoluteJointTargetPlan
    residual_rms_rad: float
    residual_peak_rad: float
    joint_limit_clip_rms_rad: float
    maximum_residual_velocity_rad_s: float


def apply_wrist_knot_residuals(
    base_plan: AbsoluteJointTargetPlan,
    *,
    knot_times_s: Sequence[float],
    internal_knots_rad: np.ndarray,
    joint_lower_rad: np.ndarray,
    joint_upper_rad: np.ndarray,
) -> ResidualPlanResult:
    """Apply smooth time-varying wrist residuals with zero endpoints."""

    times = np.asarray(knot_times_s, dtype=np.float64)
    values = np.asarray(internal_knots_rad, dtype=np.float64)
    if times.ndim != 1 or len(times) < 3 or np.any(np.diff(times) <= 0.0):
        raise ValueError("knot times must be a strictly increasing vector")
    if values.shape != (len(times) - 2, len(WRIST_JOINT_INDICES)):
        raise ValueError("internal wrist knots have the wrong shape")
    if not np.isfinite(values).all():
        raise ValueError("wrist residuals must be finite")
    if not np.isclose(times[0], base_plan.time_s[0]) or not np.isclose(
        times[-1], base_plan.time_s[-1]
    ):
        raise ValueError("residual knot endpoints must match the plan endpoints")

    all_knots = np.zeros((len(times), len(WRIST_JOINT_INDICES)), dtype=np.float64)
    all_knots[1:-1] = values
    residual = np.zeros_like(base_plan.joint_targets_rad, dtype=np.float64)
    for column, joint_index in enumerate(WRIST_JOINT_INDICES):
        residual[:, joint_index] = np.interp(
            base_plan.time_s, times, all_knots[:, column]
        )
    proposed = np.asarray(base_plan.joint_targets_rad, dtype=np.float64) + residual
    lower = np.asarray(joint_lower_rad, dtype=np.float64)
    upper = np.asarray(joint_upper_rad, dtype=np.float64)
    if lower.shape != (14,) or upper.shape != (14,):
        raise ValueError("joint limits must each contain 14 values")
    clipped = np.clip(proposed, lower[None, :], upper[None, :])
    clip_delta = clipped - proposed
    residual_velocity = np.gradient(residual, base_plan.time_s, axis=0)
    metadata = dict(base_plan.metadata)
    metadata["contact_path_optimization"] = {
        "method": "mujoco_cem_time_varying_wrist_residual",
        "knot_times_s": times.tolist(),
        "wrist_joint_names": list(WRIST_JOINT_NAMES),
        "internal_knots_rad": values.tolist(),
        "robot_command_capable": False,
        "deployment_approved": False,
    }
    plan = AbsoluteJointTargetPlan(
        time_s=base_plan.time_s.copy(),
        joint_targets_rad=clipped.astype(np.float32),
        joint_names=base_plan.joint_names,
        metadata=metadata,
    )
    return ResidualPlanResult(
        plan=plan,
        residual_rms_rad=float(np.sqrt(np.mean(np.square(residual)))),
        residual_peak_rad=float(np.max(np.abs(residual))),
        joint_limit_clip_rms_rad=float(np.sqrt(np.mean(np.square(clip_delta)))),
        maximum_residual_velocity_rad_s=float(np.max(np.abs(residual_velocity))),
    )


def score_contact_episode(result: dict[str, Any], episode_duration_s: float) -> float:
    """Dense screening score whose optimum remains the strict task success."""

    failure_time = result["first_retrieval_upright_failure_time_s"]
    upright_survival = (
        episode_duration_s if failure_time is None else float(failure_time)
    ) / episode_duration_s
    max_lift = float(result["max_lift_m"])
    lift_progress = max(0.0, min(1.0, max_lift / 0.10))
    lift_quality = float(np.exp(-0.5 * ((max_lift - 0.15) / 0.06) ** 2))
    score = (
        250.0 * float(result["success"])
        + 80.0 * float(result["lifted_once"])
        + 30.0 * float(result["bilateral_once"])
        + 100.0 * lift_progress
        + 25.0 * upright_survival
        + 20.0 * lift_quality
        + 100.0 * float(result["upright_to_retrieval"])
        + 30.0
        * float(result["hand_only_retrieval"] and result["lifted_once"])
        - 0.15 * float(result["retrieval_non_hand_contact_steps"])
        - 10.0
        * min(2.0, float(result["max_cup_contact_penetration_m"]) / 0.02)
    )
    unstable = max_lift > 0.50
    if unstable:
        score -= 100.0
    if max_lift < 0.08:
        score -= 100.0 * (0.08 - max_lift) / 0.08
    if not result["bilateral_once"]:
        score -= 50.0
    return score
