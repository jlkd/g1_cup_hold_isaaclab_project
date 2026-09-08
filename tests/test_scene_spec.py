"""Tests for the passive RGB-D/YOLO scene contract."""

from __future__ import annotations

import unittest

from hybrid_control.scene_spec import SceneSpec, nominal_training_scene


class SceneSpecTests(unittest.TestCase):
    def test_lid_to_center_geometry(self) -> None:
        scene = nominal_training_scene()
        for actual, expected in zip(
            scene.cup_center_xyz_m, (0.430, 0.0275, 0.1175), strict=True
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(scene.cup_bottom_z_m, 0.005)
        self.assertTrue(scene.validate_for_manipulation().valid)

    def test_current_far_measurement_requests_repositioning(self) -> None:
        payload = {
            "timestamp_unix_s": 123.0,
            "stable": True,
            "localization_eligible": True,
            "point_base_stabilized_m": [0.478, 0.030, 0.230],
            "target": {"confidence": 0.97},
            "projected_samples": 2000,
            "inlier_samples": 1800,
            "depth_mad_m": 0.003,
            "depth_age_s": 0.03,
            "waist_age_s": 0.01,
            "stabilized_calibration_status": "independently_validated",
            "extrinsic_status": "rigid_multipoise_v1",
        }
        scene = SceneSpec.from_viewer_payload(
            payload,
            cup_mass_kg=0.1547,
            table_top_z_m=0.005,
            table_near_edge_x_m=0.31,
        )
        validation = scene.validate_for_manipulation()
        self.assertFalse(validation.valid)
        self.assertIn("cup_outside_fixed_waist_reach_staging", validation.reasons)
        self.assertAlmostEqual(validation.required_forward_reposition_m, 0.048)

    def test_provisional_extrinsics_are_never_silently_accepted(self) -> None:
        values = nominal_training_scene().to_dict()
        values["calibration_id"] = "provisional single-pose translation"
        scene = SceneSpec(**values)
        result = scene.validate_for_manipulation()
        self.assertFalse(result.valid)
        self.assertIn(
            "extrinsic_calibration_not_independently_validated", result.reasons
        )


if __name__ == "__main__":
    unittest.main()
