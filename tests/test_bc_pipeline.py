"""CPU-only regression tests for the behavior-cloning pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_ROOT = (
    PROJECT_ROOT / "source/g1_cup_hold_isaaclab/g1_cup_hold_isaaclab"
)
sys.path.insert(0, str(MODULE_ROOT))

from learning.bc_dataset import (  # noqa: E402
    ACTION_NAMES,
    FEATURE_NAMES,
    PHASE_NAMES,
    compose_observation,
    load_bc_dataset,
    validate_bc_dataset,
)
from learning.bc_policy import (  # noqa: E402
    BCPolicy,
    evaluate_bc_policy,
    train_bc_policy,
)


def _synthetic_dataset(seed: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = 360
    observations = rng.normal(size=(rows, len(FEATURE_NAMES))).astype(np.float32)
    matrix = rng.normal(scale=0.005, size=(len(FEATURE_NAMES), len(ACTION_NAMES)))
    actions = (observations @ matrix).astype(np.float32)
    split = np.repeat(np.asarray((0, 1, 2), dtype=np.int8), (240, 60, 60))
    phase = np.arange(rows, dtype=np.int16) % len(PHASE_NAMES)
    return {
        "schema_version": np.asarray([1], dtype=np.int32),
        "feature_names": np.asarray(FEATURE_NAMES),
        "action_names": np.asarray(ACTION_NAMES),
        "phase_names": np.asarray(PHASE_NAMES),
        "split_names": np.asarray(("train", "validation", "test")),
        "observations": observations,
        "actions": actions,
        "split": split,
        "sample_weights": np.ones(rows, dtype=np.float32),
        "phase_id": phase,
        "episode_id": np.arange(rows, dtype=np.int32) // 30,
    }


def test_observation_contract_is_explicit() -> None:
    observation = compose_observation(
        q_arm_rad=np.zeros(14),
        dq_arm_rad_s=np.ones(14),
        cup_lid_xyz_base_stabilized_m=(0.478, 0.030, 0.230),
        cup_center_xyz_base_stabilized_m=(0.478, 0.030, 0.1175),
        table_top_z_base_stabilized_m=0.005,
        cup_mass_kg=0.1547,
        scene_pose_observed=True,
        target_confidence=0.97,
        depth_age_s=0.03,
        depth_valid_fraction=0.92,
        phase_id=2,
        phase_progress=0.5,
        task_progress=0.4,
    )
    assert observation.shape == (61,)
    assert len(ACTION_NAMES) == 14
    assert observation[FEATURE_NAMES.index("scene_pose_observed")] == 1.0
    assert observation[FEATURE_NAMES.index("phase_bilateral_hold_to_lift_start")] == 1.0


def test_policy_round_trip_and_training(tmp_path: Path) -> None:
    data = _synthetic_dataset()
    validate_bc_dataset(data)
    policy, report = train_bc_policy(
        data,
        hidden_sizes=(48,),
        epochs=30,
        batch_size=64,
        learning_rate=2.0e-3,
        patience=8,
        seed=8,
    )
    assert report["test"]["rmse_rad"] < report["test"]["zero_action_baseline_rmse_rad"]
    path = policy.save(tmp_path)
    restored = BCPolicy.load(path)
    sample = data["observations"][:7]
    np.testing.assert_allclose(policy.predict(sample), restored.predict(sample))


def test_generated_dataset_and_checkpoint_are_compatible() -> None:
    dataset_path = PROJECT_ROOT / "assets/generated/bc_dataset_v1"
    model_path = PROJECT_ROOT / "logs/bc_demo_v1/model.npz"
    if not dataset_path.exists() or not model_path.exists():
        return
    data = load_bc_dataset(dataset_path)
    policy = BCPolicy.load(model_path)
    metrics = evaluate_bc_policy(policy, data, split=2)
    assert data["observations"].shape == (9399, 61)
    assert metrics["rmse_rad"] < metrics["zero_action_baseline_rmse_rad"]


def test_dagger_npz_aliases_load_for_nonlinear_retraining(tmp_path: Path) -> None:
    data = _synthetic_dataset()
    path = tmp_path / "dagger.npz"
    named_splits = np.asarray(("train", "validation", "test"))[data["split"]]
    phase_columns = [
        FEATURE_NAMES.index(f"phase_{phase_name}") for phase_name in PHASE_NAMES
    ]
    data["observations"][:, phase_columns] = 0.0
    data["observations"][np.arange(360), np.asarray(phase_columns)[data["phase_id"]]] = 1.0
    np.savez_compressed(
        path,
        observations=data["observations"],
        expert_actions=data["actions"],
        split=named_splits,
        weights=np.full(360, 2.0, dtype=np.float32),
        feature_names=data["feature_names"],
        action_names=data["action_names"],
    )
    loaded = load_bc_dataset(path)
    np.testing.assert_array_equal(loaded["split"], data["split"])
    np.testing.assert_array_equal(loaded["phase_id"], data["phase_id"])
    np.testing.assert_allclose(loaded["sample_weights"], 2.0)
