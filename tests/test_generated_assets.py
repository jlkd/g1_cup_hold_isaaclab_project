#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fast structural tests for generated G1 cup-holding assets."""

from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATED = PROJECT_ROOT / "assets" / "generated"


class GeneratedAssetTests(unittest.TestCase):
    """Verify that training cannot silently fall back to visual-only geometry."""

    def test_both_rubber_hands_have_collision_meshes(self) -> None:
        root = ET.parse(GENERATED / "g1_29dof_collidable.urdf").getroot()
        links = {link.attrib["name"]: link for link in root.findall("link")}
        for name in ("left_rubber_hand", "right_rubber_hand"):
            self.assertIn(name, links)
            collisions = links[name].findall("collision")
            self.assertGreaterEqual(len(collisions), 1)
            self.assertIsNotNone(collisions[0].find("geometry/mesh"))

    def test_all_cup_sections_have_collision_geometry(self) -> None:
        root = ET.parse(GENERATED / "measured_cup.urdf").getroot()
        collisions = root.findall(".//collision/geometry/cylinder")
        self.assertEqual(len(collisions), 3)
        radii = sorted(float(item.attrib["radius"]) for item in collisions)
        total_height = sum(float(item.attrib["length"]) for item in collisions)
        self.assertEqual(radii, [0.035, 0.04, 0.0475])
        self.assertAlmostEqual(total_height, 0.225, places=6)

    def test_cup_matches_accepted_dimensions(self) -> None:
        root = ET.parse(GENERATED / "measured_cup.urdf").getroot()
        cylinders = root.findall(".//visual/geometry/cylinder")
        radii = sorted(float(item.attrib["radius"]) for item in cylinders)
        total_height = sum(float(item.attrib["length"]) for item in cylinders)
        self.assertEqual(radii, [0.035, 0.04, 0.0475])
        self.assertAlmostEqual(total_height, 0.225, places=6)

    def test_measured_mass_cup_assets_are_separate(self) -> None:
        expected = {
            "measured_cup_empty.urdf": 0.1547,
            "measured_cup_filled.urdf": 0.4491,
        }
        for name, mass in expected.items():
            root = ET.parse(GENERATED / name).getroot()
            actual = float(root.find("link/inertial/mass").attrib["value"])
            self.assertAlmostEqual(actual, mass, places=7)

    def test_prior_has_all_upper_body_joints_and_keyframes(self) -> None:
        prior = json.loads((GENERATED / "hold_prior.json").read_text(encoding="utf-8"))
        joints = prior["controlled_joint_order"]
        self.assertEqual(len(joints), 17)
        self.assertEqual(joints[0:3], ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"])
        self.assertEqual(set(prior["keyframes"]), {"approach", "precontact", "squeeze", "lift"})
        for keyframe in prior["keyframes"].values():
            self.assertEqual(set(keyframe), set(joints))

    def test_expert_export_taxonomy_and_phase_correction(self) -> None:
        export = GENERATED / "expert_dataset_v2"
        manifest = json.loads((export / "dataset_manifest.json").read_text())
        self.assertEqual(manifest["source_episode_count"], 56)
        self.assertEqual(manifest["trajectory_class_counts"]["nominal_success"], 28)
        self.assertEqual(manifest["trajectory_class_counts"]["low_lift_success"], 6)
        self.assertEqual(manifest["trajectory_class_counts"]["failure"], 10)
        correction = manifest["phase_semantics"]["correction"]
        self.assertEqual(correction["raw_phase"], "lift_apex")
        self.assertEqual(correction["canonical_boundary"], "lower_start")
        self.assertEqual(
            manifest["waist_front_to_table_near_edge"]["interval_m"], [0.25, 0.31]
        )

        with np.load(export / "expert_motion_prior.npz", allow_pickle=False) as prior:
            self.assertEqual(prior["nominal_phase_q17_median"].shape, (6, 17))
            self.assertEqual(prior["nominal_segment_q14_median"].shape, (5, 64, 14))
            self.assertEqual(prior["nominal_source_episodes"].shape, (28,))
            self.assertEqual(prior["low_lift_source_episodes"].shape, (6,))
            self.assertTrue(np.isfinite(prior["nominal_segment_q17_median"]).all())

    def test_retargeted_expert_prior_is_arm_only_and_reachable(self) -> None:
        prior = json.loads((GENERATED / "expert_reach_prior.json").read_text())
        self.assertEqual(len(prior["controlled_joint_order"]), 14)
        self.assertTrue(
            all("waist" not in name for name in prior["controlled_joint_order"])
        )
        self.assertEqual(len(prior["controller_owned_joints"]), 3)
        self.assertEqual(prior["raw_phase_mapping"]["lift_apex"], "lower_start")
        self.assertAlmostEqual(prior["cup_center_from_pelvis_m"][0], 0.43)
        times = [item["time_s"] for item in prior["timeline"]]
        self.assertTrue(all(right > left for left, right in zip(times, times[1:])))
        for phase_metrics in prior["metrics"].values():
            self.assertLess(max(phase_metrics.values()), 0.002)


if __name__ == "__main__":
    unittest.main()
