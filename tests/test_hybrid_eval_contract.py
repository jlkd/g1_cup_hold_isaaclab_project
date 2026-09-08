from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from hybrid_control.joint_target_plan import (
    ARM_JOINT_NAMES,
    AbsoluteJointTargetPlan,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    PROJECT_ROOT
    / "source/g1_cup_hold_isaaclab/g1_cup_hold_isaaclab/tasks"
)


def test_absolute_joint_plan_round_trip_and_interpolation(tmp_path: Path):
    targets = np.stack(
        (
            np.zeros(14, dtype=np.float32),
            np.ones(14, dtype=np.float32),
            3.0 * np.ones(14, dtype=np.float32),
        )
    )
    plan = AbsoluteJointTargetPlan(
        time_s=np.asarray((0.0, 1.0, 3.0)),
        joint_targets_rad=targets,
        metadata={"source": "test"},
    )
    restored = AbsoluteJointTargetPlan.load(plan.save(tmp_path / "plan.npz"))
    assert restored.joint_names == ARM_JOINT_NAMES
    assert restored.metadata == {"source": "test"}
    assert np.allclose(restored.sample(np.asarray((-1.0, 0.5, 2.0, 9.0)))[:, 0],
                       (0.0, 0.5, 2.0, 3.0))


def test_absolute_joint_plan_rejects_contract_errors():
    with pytest.raises(ValueError):
        AbsoluteJointTargetPlan(np.asarray((0.0, 0.0)), np.zeros((2, 14)))
    with pytest.raises(ValueError):
        AbsoluteJointTargetPlan(
            np.asarray((0.0, 1.0)),
            np.zeros((2, 14)),
            joint_names=tuple(reversed(ARM_JOINT_NAMES)),
        )


def test_hybrid_environment_is_isolated_absolute_target_subclass():
    environment_path = TASKS / "g1_cup_hybrid_eval_env.py"
    text = environment_path.read_text(encoding="utf-8")
    ast.parse(text)
    assert "class G1CupHybridEvalEnv(G1CupExpertEnv)" in text
    assert "def _pre_physics_step" in text
    assert "desired = self._baseline +" not in text
    assert "actions.clamp(-1.0, 1.0)" not in text
    assert "torch.minimum(self._actions, upper)" in text
    assert "self._targets[:, self._waist_ids] = 0.0" in text
    config = (TASKS / "g1_cup_hybrid_eval_env_cfg.py").read_text(
        encoding="utf-8"
    )
    ast.parse(config)
    assert "class G1CupHybridEvalEnvCfg(G1CupExpertEnvCfg)" in config
    assert 'action_contract = "absolute_arm_joint_position_target_rad"' in config

    # The existing PPO task retains its residual action interpretation.
    expert = (TASKS / "g1_cup_expert_env.py").read_text(encoding="utf-8")
    assert "actions.clamp(-1.0, 1.0)" in expert
    assert "self._baseline + self._residual_scale * self._actions" in expert


def test_only_new_hybrid_id_is_added_and_existing_ids_remain():
    registry = (TASKS / "__init__.py").read_text(encoding="utf-8")
    assert registry.count("Isaac-G1-Cup-Hybrid-Eval-Direct-v0") == 1
    assert registry.count("Isaac-G1-Cup-Expert-Reach-Direct-v0") == 1
    assert registry.count("Isaac-G1-Cup-Hold-Residual-Direct-v0") == 1
    assert "g1_cup_hybrid_eval_env:G1CupHybridEvalEnv" in registry
    assert "g1_cup_hybrid_eval_env_cfg:G1CupHybridEvalEnvCfg" in registry


def test_hybrid_cli_has_all_method_adapters_without_robot_publishers():
    script = (PROJECT_ROOT / "scripts/play_hybrid_methods.py").read_text(
        encoding="utf-8"
    )
    ast.parse(script)
    for method in ("expert-prior", "dmp-ik", "bc", "dagger"):
        assert method in script
    assert "AbsoluteJointTargetPlan" in script
    assert "compose_observation" in script
    assert "historic-unobserved" in script
    assert "sim-observed" in script
    assert '"--cup-mass"' in script
    assert 'choices=("empty", "filled")' in script
    assert "configure_cup_variant(cfg, args.cup_mass)" in script
    assert "bc_observations(task, previous_delta, cup_mass_kg)" in script
    assert '"cup_mass_kg": cup_mass_kg' in script
    assert "rt/lowcmd" not in script
    assert "unitree_sdk" not in script


def test_hybrid_cup_variants_keep_asset_and_observation_mass_coupled():
    config_path = TASKS / "g1_cup_hybrid_eval_env_cfg.py"
    text = config_path.read_text(encoding="utf-8")
    ast.parse(text)
    assert '"assets/generated/measured_cup_empty.urdf"' in text
    assert '"assets/generated/measured_cup_filled.urdf"' in text
    assert "0.1547" in text
    assert "0.4491" in text
    assert "cfg.cup.spawn.asset_path = str(asset_path)" in text
    assert "return asset_path, mass_kg" in text
