#!/usr/bin/env python3
"""CPU/offline tests for the fixed-waist dual-arm IK safety gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hybrid_control import (
    CupConditionedCartesianDMP,
    DualArmIKPlanner,
    IKUnreachableError,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERT_PRIOR = PROJECT_ROOT / "assets/generated/expert_reach_prior.json"
URDF = PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf"
HAS_PINOCCHIO = importlib.util.find_spec("pinocchio") is not None


@unittest.skipUnless(HAS_PINOCCHIO, "Pinocchio is not installed in this Python environment")
class DualArmIKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cartesian = CupConditionedCartesianDMP.from_expert_prior(EXPERT_PRIOR)
        cls.planner = DualArmIKPlanner.from_urdf(
            URDF, expert_prior_path=EXPERT_PRIOR
        )
        cls.nominal_cartesian = cls.cartesian.sample(
            (0.4300, 0.0275, 0.1175), samples=61
        )
        cls.nominal = cls.planner.plan(cls.nominal_cartesian)

    def test_nominal_fixed_waist_plan_is_reachable_and_bounded(self) -> None:
        result = self.nominal
        self.assertTrue(result.report.reachable)
        self.assertLess(result.report.max_position_error_m, 0.002)
        self.assertEqual(result.joint_positions_rad.shape, (61, 14))
        self.assertEqual(result.joint_names, tuple(self.cartesian_joint_names()))
        lower, upper = self.planner.joint_limits_rad()
        self.assertTrue(np.all(result.joint_positions_rad >= lower[None, :]))
        self.assertTrue(np.all(result.joint_positions_rad <= upper[None, :]))
        self.assertEqual(result.report.joint_limit_clip_count, 0)
        self.assertGreater(result.report.minimum_joint_limit_margin_rad, 0.0)
        self.assertTrue(result.sample_reachable.all())

    @staticmethod
    def cartesian_joint_names() -> tuple[str, ...]:
        payload = json.loads(EXPERT_PRIOR.read_text(encoding="utf-8"))
        return tuple(payload["controlled_joint_order"])

    def test_sequential_solution_reports_continuity(self) -> None:
        result = self.nominal
        measured = float(np.max(np.abs(np.diff(result.joint_positions_rad, axis=0))))
        self.assertAlmostEqual(result.report.maximum_joint_step_rad, measured)
        self.assertLess(measured, 0.45)

    def test_real_point_0478_fails_cleanly_with_fixed_waist(self) -> None:
        shifted = self.cartesian.sample((0.4780, 0.0300, 0.1175), samples=61)
        with self.assertRaises(IKUnreachableError) as caught:
            self.planner.plan(shifted)
        report = caught.exception.report
        self.assertFalse(report.reachable)
        self.assertGreater(report.max_position_error_m, 0.02)
        self.assertIn(report.worst_phase, ("lift_start", "lower_start"))
        self.assertIn("no executable joint plan", str(caught.exception))

    def test_unreachable_plan_requires_explicit_diagnostic_opt_in(self) -> None:
        shifted = self.cartesian.sample((0.4780, 0.0300, 0.1175), samples=31)
        diagnostic = self.planner.plan(shifted, abort_on_unreachable=False)
        self.assertFalse(diagnostic.report.reachable)
        self.assertTrue((~diagnostic.sample_reachable).any())
        self.assertGreater(diagnostic.position_errors_m.max(), 0.01)

    def test_npz_contract_matches_absolute_joint_evaluator(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = self.nominal.save_npz(
                Path(temporary) / "nominal_dmp_ik.npz",
                metadata={"method": "cup_conditioned_dmp_ik"},
            )
            with np.load(output, allow_pickle=False) as payload:
                self.assertEqual(
                    payload["schema_version"].item(),
                    "g1-absolute-arm-joint-plan-v1",
                )
                np.testing.assert_allclose(
                    payload["joint_targets_rad"], self.nominal.joint_positions_rad
                )
                self.assertEqual(tuple(payload["joint_names"].astype(str)), self.nominal.joint_names)
                self.assertEqual(payload["reachable"].dtype, np.bool_)
                metadata = json.loads(payload["metadata_json"].item())
                self.assertEqual(
                    metadata["user_metadata"]["method"], "cup_conditioned_dmp_ik"
                )
                self.assertTrue(metadata["reachability"]["reachable"])


if __name__ == "__main__":
    unittest.main()
