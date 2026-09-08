"""Fast contracts for offline contact-path residual generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hybrid_control import AbsoluteJointTargetPlan
from sim2sim.contact_path_optimization import (
    WRIST_JOINT_INDICES,
    apply_wrist_knot_residuals,
    score_contact_episode,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz"


def test_zero_knot_residual_preserves_plan_exactly() -> None:
    plan = AbsoluteJointTargetPlan.load(PLAN)
    result = apply_wrist_knot_residuals(
        plan,
        knot_times_s=(plan.time_s[0], 6.0, 10.0, 15.0, plan.time_s[-1]),
        internal_knots_rad=np.zeros((3, len(WRIST_JOINT_INDICES))),
        joint_lower_rad=np.full(14, -10.0),
        joint_upper_rad=np.full(14, 10.0),
    )
    np.testing.assert_array_equal(
        result.plan.joint_targets_rad, plan.joint_targets_rad
    )
    assert result.residual_rms_rad == 0.0
    assert result.joint_limit_clip_rms_rad == 0.0


def test_contact_score_rejects_nonphysical_flight() -> None:
    base = {
        "success": False,
        "lifted_once": True,
        "bilateral_once": True,
        "first_retrieval_upright_failure_time_s": None,
        "max_lift_m": 0.15,
        "final_placement_error_m": 0.01,
        "final_upright": 0.95,
        "final_bilateral_contact": True,
        "retrieval_non_hand_contact_steps": 0,
        "hand_only_retrieval": True,
        "upright_to_retrieval": True,
        "max_cup_contact_penetration_m": 0.001,
    }
    stable = score_contact_episode(base, 20.0)
    flight = score_contact_episode(
        {**base, "max_lift_m": 2.0, "final_placement_error_m": 2.0}, 20.0
    )
    assert stable > flight + 50.0


def test_contact_score_rejects_do_nothing_upright_solution() -> None:
    successful_progress = {
        "success": False,
        "lifted_once": True,
        "bilateral_once": True,
        "first_retrieval_upright_failure_time_s": None,
        "max_lift_m": 0.12,
        "final_placement_error_m": 0.02,
        "final_upright": 0.90,
        "final_bilateral_contact": True,
        "retrieval_non_hand_contact_steps": 0,
        "hand_only_retrieval": True,
        "upright_to_retrieval": True,
        "max_cup_contact_penetration_m": 0.001,
    }
    do_nothing = {
        **successful_progress,
        "lifted_once": False,
        "bilateral_once": False,
        "max_lift_m": 0.02,
        "final_placement_error_m": 0.0,
        "final_upright": 1.0,
        "final_bilateral_contact": False,
    }
    assert score_contact_episode(successful_progress, 20.0) > (
        score_contact_episode(do_nothing, 20.0) + 100.0
    )
