#!/usr/bin/env python3
"""CPU-only tests for the cup-conditioned Cartesian DMP."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from hybrid_control import CupConditionedCartesianDMP, DiscreteDMP


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERT_PRIOR = PROJECT_ROOT / "assets/generated/expert_reach_prior.json"


class DiscreteDMPTests(unittest.TestCase):
    def test_generic_rollout_is_finite_and_hits_boundary_contract(self) -> None:
        time = np.linspace(0.0, 2.0, 401)
        position = np.stack(
            (
                0.2 + 0.3 * time / 2.0 + 0.04 * np.sin(np.pi * time / 2.0),
                -0.1 + 0.06 * np.sin(2.0 * np.pi * time / 2.0),
            ),
            axis=1,
        )
        dmp = DiscreteDMP(n_dims=2, n_basis=64).fit(time, position)
        rollout_time, rollout, velocity = dmp.rollout(samples=401)
        self.assertEqual(rollout.shape, position.shape)
        self.assertTrue(np.isfinite(velocity).all())
        np.testing.assert_allclose(rollout[0], position[0], atol=1.0e-12)
        np.testing.assert_allclose(rollout[-1], position[-1], atol=1.0e-12)
        self.assertLess(float(np.sqrt(np.mean((rollout - position) ** 2))), 0.025)
        self.assertAlmostEqual(float(rollout_time[-1]), 2.0)

    def test_invalid_demo_is_rejected(self) -> None:
        dmp = DiscreteDMP(n_dims=1)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            dmp.fit(np.array([0.0] * 8), np.zeros((8, 1)))
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            dmp.rollout(samples=20)


class CupConditionedDMPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prior = CupConditionedCartesianDMP.from_expert_prior(EXPERT_PRIOR)

    def test_loads_existing_expert_prior_without_isaac(self) -> None:
        self.assertEqual(self.prior.phase_names[0], "approach")
        self.assertEqual(self.prior.phase_names[-1], "release")
        self.assertEqual(self.prior.source_waypoints_relative_m.shape[1:], (2, 3))
        self.assertGreaterEqual(self.prior.source_waypoints_relative_m.shape[0], 8)
        self.assertTrue(self.prior.source_path.endswith("expert_reach_prior.json"))

    def test_translation_conditioning_is_exact(self) -> None:
        nominal = np.array((0.4300, 0.0275, 0.1175))
        observed = np.array((0.4780, 0.0300, 0.1175))
        nominal_plan = self.prior.sample(nominal, samples=257)
        observed_plan = self.prior.sample(observed, samples=257)
        expected_shift = observed - nominal
        np.testing.assert_allclose(
            observed_plan.positions_m - nominal_plan.positions_m,
            np.broadcast_to(expected_shift, observed_plan.positions_m.shape),
            atol=2.0e-12,
        )
        np.testing.assert_allclose(
            observed_plan.velocities_mps,
            nominal_plan.velocities_mps,
            atol=2.0e-12,
        )

    def test_phase_labels_follow_canonical_lift_then_lower_semantics(self) -> None:
        plan = self.prior.sample(self.prior.reference_cup_center_m, samples=1001)
        labels = plan.phase_labels().tolist()
        first_occurrence = [labels.index(name) for name in self.prior.phase_names]
        self.assertEqual(first_occurrence, sorted(first_occurrence))
        self.assertLess(labels.index("lift_start"), labels.index("lower_start"))

    def test_source_waypoints_preserve_bilateral_hold_offsets(self) -> None:
        cup = np.array((0.4780, 0.0300, 0.1175))
        waypoints = self.prior.source_waypoints_for_cup(cup)
        # Locate the exact lift_start waypoint by source time.
        lift_time = self.prior.phase_times_s[
            self.prior.phase_names.index("lift_start")
        ]
        index = int(np.flatnonzero(np.isclose(self.prior.source_waypoint_times_s, lift_time))[0])
        np.testing.assert_allclose(waypoints[index, 0] - cup, (0.0, 0.058, 0.0225))
        np.testing.assert_allclose(waypoints[index, 1] - cup, (0.0, -0.058, 0.0225))

    def test_time_scaling_preserves_geometry_and_scales_velocity(self) -> None:
        cup = self.prior.reference_cup_center_m
        normal = self.prior.sample(cup, samples=301)
        slow = self.prior.sample(cup, samples=301, duration_s=2.0 * self.prior.duration_s)
        np.testing.assert_allclose(slow.positions_m, normal.positions_m, atol=2.0e-12)
        np.testing.assert_allclose(slow.velocities_mps, 0.5 * normal.velocities_mps, atol=2.0e-12)
        self.assertAlmostEqual(float(slow.time_s[-1]), 2.0 * self.prior.duration_s)

    def test_plan_is_read_only_and_bad_cup_pose_is_rejected(self) -> None:
        plan = self.prior.sample(self.prior.reference_cup_center_m, samples=32)
        with self.assertRaises(ValueError):
            plan.positions_m[0, 0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "shape"):
            self.prior.sample((0.4, 0.0), samples=32)
        with self.assertRaisesRegex(ValueError, "finite"):
            self.prior.sample((0.4, np.nan, 0.1), samples=32)


if __name__ == "__main__":
    unittest.main()
