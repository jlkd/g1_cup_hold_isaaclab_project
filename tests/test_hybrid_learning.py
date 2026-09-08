from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hybrid_learning.comparison import compare_offline, compare_rollouts
from hybrid_learning.dagger import BetaSchedule, DAggerDataset, collect_dagger_iteration
from hybrid_learning.policies import NumpyRidgePolicy


class LinearPolicy:
    def __init__(self, gain: float):
        self.gain = gain

    def predict(self, observations):
        observations = np.asarray(observations)
        return self.gain * observations[:, :2]


class TinyEnv:
    def __init__(self):
        self.state = np.zeros(2, dtype=np.float32)
        self.steps = 0

    def reset(self, seed=None):
        self.state[:] = (0.2, -0.1)
        self.steps = 0
        return self.state.copy(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        self.state = self.state + action
        self.steps += 1
        success = bool(np.linalg.norm(self.state) < 0.02)
        done = success or self.steps >= 4
        return self.state.copy(), -float(np.linalg.norm(self.state)), done, False, {
            "success": success,
            "terminal_reason": "success" if success else "timeout",
        }

    def close(self):
        pass


def make_dataset(count=32):
    generator = np.random.default_rng(3)
    observations = generator.normal(size=(count, 3)).astype(np.float32)
    actions = np.stack(
        (0.5 * observations[:, 0] - observations[:, 2], observations[:, 1] + 0.2),
        axis=1,
    ).astype(np.float32)
    return DAggerDataset.from_arrays(
        observations,
        actions,
        episode_id=[f"ep_{index // 8}" for index in range(count)],
        step_id=np.arange(count) % 8,
        split=np.full(count, "train"),
        feature_names=("x", "y", "z"),
        action_names=("a", "b"),
    )


def test_dataset_round_trip_and_bc_alias(tmp_path: Path):
    dataset = make_dataset()
    path = dataset.save(tmp_path / "aggregate.npz")
    with np.load(path, allow_pickle=False) as payload:
        assert np.array_equal(payload["actions"], payload["expert_actions"])
        assert np.array_equal(payload["weights"], payload["sample_weights"])
        assert payload["observations"].shape == (32, 3)
    restored = DAggerDataset.load(path)
    assert restored.feature_names == ("x", "y", "z")
    assert restored.action_names == ("a", "b")
    assert restored.summary()["samples"] == 32


def test_native_bc_numeric_splits_and_weights_are_normalized(tmp_path: Path):
    dataset = make_dataset(6)
    path = tmp_path / "native_bc.npz"
    with path.open("wb") as stream:
        np.savez_compressed(
            stream,
            observations=dataset.observations,
            actions=dataset.actions,
            split=np.asarray((0, 0, 0, 1, 2, 2), dtype=np.int8),
            sample_weights=np.arange(1, 7, dtype=np.float32),
            feature_names=np.asarray(dataset.feature_names),
            action_names=np.asarray(dataset.action_names),
        )
    restored = DAggerDataset.load(path)
    assert restored.split.tolist() == [
        "train",
        "train",
        "train",
        "validation",
        "test",
        "test",
    ]
    assert np.array_equal(restored.weights, np.arange(1, 7, dtype=np.float32))
    assert restored.training_mask().tolist() == [True, True, True, False, False, False]


def test_ridge_policy_fits_and_saves(tmp_path: Path):
    dataset = make_dataset(80)
    policy = dataset.fit_ridge(l2=1.0e-8)
    assert np.max(np.abs(policy.predict(dataset.observations) - dataset.actions)) < 1.0e-4
    restored = NumpyRidgePolicy.load(policy.save(tmp_path / "model"))
    assert np.allclose(restored.predict(dataset.observations), dataset.actions, atol=1.0e-4)


def test_beta_schedule_validation():
    schedule = BetaSchedule(start=1.0, decay=0.5, minimum=0.2)
    assert [schedule.value(index) for index in range(4)] == [1.0, 0.5, 0.25, 0.2]
    with pytest.raises(ValueError):
        BetaSchedule(start=1.2)


def test_dagger_queries_expert_on_learner_states():
    batch, metrics = collect_dagger_iteration(
        TinyEnv(),
        LinearPolicy(-1.0),
        LinearPolicy(0.5),
        iteration=2,
        episodes=3,
        max_steps=4,
        seed=7,
        beta=0.0,
    )
    assert len(batch.observations) == 12
    assert np.allclose(batch.actions, -batch.observations[:, :2])
    assert np.allclose(batch.executed_actions, 0.5 * batch.observations[:, :2])
    assert metrics["expert_execution_fraction"] == 0.0
    assert np.all(batch.iteration == 2)


def test_three_method_offline_ranking():
    observations = np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.5]], dtype=np.float32)
    targets = -observations
    dataset = DAggerDataset.from_arrays(observations, targets)
    report = compare_offline(
        dataset,
        {
            "deterministic_ik": LinearPolicy(-1.0),
            "behavior_cloning": LinearPolicy(-0.8),
            "bc_plus_residual": LinearPolicy(-0.95),
        },
    )
    assert report["ranking_by_rmse"] == [
        "deterministic_ik",
        "bc_plus_residual",
        "behavior_cloning",
    ]


def test_three_method_paired_rollouts():
    report = compare_rollouts(
        TinyEnv,
        {
            "deterministic_ik": LinearPolicy(-1.0),
            "behavior_cloning": LinearPolicy(-0.25),
            "bc_plus_residual": LinearPolicy(-0.8),
        },
        seeds=(1, 2, 3),
        max_steps=4,
    )
    assert report["methods"]["deterministic_ik"]["success_rate"] == 1.0
    assert report["best_method"] == "deterministic_ik"
