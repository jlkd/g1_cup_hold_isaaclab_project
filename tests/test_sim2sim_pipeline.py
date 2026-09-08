#!/usr/bin/env python3
"""Fast structural tests for the independent MuJoCo replay contract."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np

from hybrid_control import AbsoluteJointTargetPlan
from sim2sim.plan_audit import audit_plan


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz"
URDF = PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf"
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


class PlanAuditTests(unittest.TestCase):
    def test_nominal_plan_passes_explicit_kinematic_gate(self) -> None:
        report = audit_plan(PLAN, URDF)
        self.assertTrue(report["kinematic_gate_pass"])
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["samples"], 241)
        self.assertLess(report["global"]["maximum_target_velocity_rad_s"], 4.0)
        self.assertGreater(report["global"]["minimum_position_margin_rad"], 0.06)
        self.assertFalse(report["torque_gate_evaluated"])


@unittest.skipUnless(HAS_MUJOCO, "MuJoCo is not installed")
class MujocoModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import mujoco

        from sim2sim.mujoco_replay import MujocoReplayConfig, build_model

        cls.mujoco = mujoco
        cls.plan = AbsoluteJointTargetPlan.load(PLAN)
        cls.config = MujocoReplayConfig(plan_path=PLAN, cup_jitter_m=0.0)
        cls.bundle = build_model(cls.config, cls.plan)

    def test_model_has_fixed_robot_free_cup_and_all_actuators(self) -> None:
        model = self.bundle.model
        self.assertEqual(model.nu, 29)
        self.assertEqual(model.nq, 36)  # 29 robot hinges + 7-DOF free cup
        self.assertEqual(len(self.bundle.arm_actuator_ids), 14)
        self.assertEqual(len(self.bundle.cup_geom_ids), 3)

    def test_visual_meshes_remain_collision_disabled(self) -> None:
        model = self.bundle.model
        disabled_visuals = [
            index
            for index in range(model.ngeom)
            if int(model.geom_group[index]) == 1
            and int(model.geom_contype[index]) == 0
            and int(model.geom_conaffinity[index]) == 0
        ]
        self.assertEqual(len(disabled_visuals), 35)
        active_robot_collisions = [
            index
            for index in self.bundle.robot_geom_ids
            if int(model.geom_contype[index]) != 0
        ]
        self.assertEqual(len(active_robot_collisions), 38)

    def test_pelvis_offset_and_cup_mass_match_isaac_scene(self) -> None:
        model = self.bundle.model
        data = self.mujoco.MjData(model)
        self.mujoco.mj_forward(model, data)
        waist = self.mujoco.mj_name2id(
            model, self.mujoco.mjtObj.mjOBJ_BODY, "waist_yaw_link"
        )
        self.assertAlmostEqual(float(data.xpos[waist, 2]), 0.740, places=6)
        self.assertAlmostEqual(
            float(model.body_mass[self.bundle.cup_body_id]), 0.1547, places=7
        )

    def test_reset_state_is_finite_and_uses_expected_arm_order(self) -> None:
        from sim2sim.mujoco_replay import _reset_episode

        data = _reset_episode(self.bundle, self.plan, 0.430, 0.0275)
        self.assertTrue(np.isfinite(data.qpos).all())
        np.testing.assert_allclose(
            data.qpos[self.bundle.arm_qpos_addresses],
            self.plan.joint_targets_rad[0],
            atol=1.0e-7,
        )

    def test_explicit_hand_cup_friction_changes_only_six_contact_pairs(self) -> None:
        from sim2sim.mujoco_replay import MujocoReplayConfig, build_model

        coefficient = 0.3915
        bundle = build_model(
            MujocoReplayConfig(
                plan_path=PLAN,
                cup_jitter_m=0.0,
                hand_cup_friction=coefficient,
            ),
            self.plan,
        )
        model = bundle.model
        self.assertEqual(model.npair, 6)
        np.testing.assert_allclose(
            model.pair_friction[:, :2], coefficient, atol=1.0e-12
        )
        hand = self.mujoco.mj_name2id(
            model, self.mujoco.mjtObj.mjOBJ_GEOM, "left_hand_collision"
        )
        cup = self.mujoco.mj_name2id(
            model, self.mujoco.mjtObj.mjOBJ_GEOM, "cup_holding_band"
        )
        table = self.mujoco.mj_name2id(
            model, self.mujoco.mjtObj.mjOBJ_GEOM, "table"
        )
        self.assertAlmostEqual(float(model.geom_friction[hand, 0]), 1.0)
        self.assertAlmostEqual(float(model.geom_friction[cup, 0]), 1.4)
        self.assertAlmostEqual(float(model.geom_friction[table, 0]), 1.0)

    def test_explicit_pair_rejects_proxy_hand_ablation(self) -> None:
        from sim2sim.mujoco_replay import MujocoReplayConfig

        with self.assertRaisesRegex(ValueError, "requires the measured mesh"):
            MujocoReplayConfig(
                plan_path=PLAN,
                hand_cup_friction=0.66,
                hand_collision_model="proxy",
            ).validate()


if __name__ == "__main__":
    unittest.main()
