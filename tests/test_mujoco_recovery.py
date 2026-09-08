#!/usr/bin/env python3
"""Fast contract tests for bounded MuJoCo contact recovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sim2sim.recovery_env import G1MujocoRecoveryEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLAN = PROJECT_ROOT / "assets/generated/dmp_ik_nominal_x0430.npz"
ROBUST_PLAN = (
    PROJECT_ROOT / "assets/generated/dmp_ik_retrieval_cem_material_robust.npz"
)


def test_recovery_observation_and_action_contract() -> None:
    env = G1MujocoRecoveryEnv(
        plan_path=PLAN,
        cup_jitter_m=0.0005,
        seed=73,
    )
    observation, info = env.reset(seed=73)
    assert observation.shape == (62,)
    assert env.action_space.shape == (14,)
    assert len(env.observation_names) == 62
    assert np.isfinite(observation).all()
    assert info["cup_mass_kg"] == pytest.approx(0.1547)
    next_observation, reward, terminated, truncated, _ = env.step(
        np.zeros(14, dtype=np.float32)
    )
    assert np.isfinite(next_observation).all()
    assert np.isfinite(reward)
    assert not terminated
    assert not truncated
    env.close()


def test_recovery_residual_limit_is_hard_bounded() -> None:
    with pytest.raises(ValueError, match="residual_limit_rad"):
        G1MujocoRecoveryEnv(plan_path=PLAN, residual_limit_rad=0.081)


def test_hand_cup_penetration_limit_is_validated() -> None:
    with pytest.raises(ValueError, match="max_contact_penetration_m"):
        G1MujocoRecoveryEnv(plan_path=PLAN, max_contact_penetration_m=0.0009)


def test_recovery_randomizes_only_explicit_hand_cup_pairs() -> None:
    env = G1MujocoRecoveryEnv(
        plan_path=PLAN,
        hand_cup_friction=0.94,
        randomize_hand_cup_friction=True,
        hand_cup_friction_range=(0.80, 0.87),
    )
    _, info = env.reset(seed=73)
    assert 0.80 <= info["hand_cup_friction"] <= 0.87
    assert env.model.npair == 6
    np.testing.assert_allclose(
        env.model.pair_friction[:, :2], info["hand_cup_friction"]
    )
    env.close()


def test_zero_action_reproduces_nominal_lift_and_failure() -> None:
    env = G1MujocoRecoveryEnv(
        plan_path=PLAN,
        cup_jitter_m=0.0005,
        seed=73,
    )
    observation, _ = env.reset(seed=73)
    terminated = truncated = False
    info = {}
    while not (terminated or truncated):
        observation, _, terminated, truncated, info = env.step(
            np.zeros(14, dtype=np.float32)
        )
    metrics = info["episode_metrics"]
    assert metrics["success"] is False
    assert metrics["bilateral_once"] is True
    assert metrics["lifted_once"] is False
    assert metrics["non_hand_contact_steps"] > 0
    assert metrics["episode_time_s"] < env.phase_time["lower_start"]
    env.close()


def test_full_sequence_runs_through_release_without_final_upright_gate() -> None:
    env = G1MujocoRecoveryEnv(
        plan_path=ROBUST_PLAN,
        cup_jitter_m=0.0,
        hand_cup_friction=0.94,
        evaluate_full_sequence=True,
        max_contact_penetration_m=0.006,
        seed=73,
    )
    observation, _ = env.reset(seed=73)
    terminated = truncated = False
    info = {}
    while not (terminated or truncated):
        observation, _, terminated, truncated, info = env.step(
            np.zeros(14, dtype=np.float32)
        )
    metrics = info["episode_metrics"]
    assert metrics["success"] is True
    assert metrics["sequence_completed"] is True
    assert metrics["episode_time_s"] >= env.phase_time["release"]
    assert metrics["max_hand_cup_penetration_m"] <= 0.006
    # The user requires release, not a final standing-cup outcome.
    assert "final_upright" in metrics
    env.close()
