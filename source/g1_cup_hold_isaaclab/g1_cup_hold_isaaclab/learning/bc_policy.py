"""Small dependency-free NumPy MLP for offline behavior cloning.

The policy predicts a 100 ms arm joint-position delta.  It never publishes a
robot command and its saved model is data-only ``.npz`` (no pickle).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .bc_dataset import ACTION_NAMES, FEATURE_NAMES, PHASE_NAMES, validate_bc_dataset


MODEL_SCHEMA_VERSION = 1


def _as_2d(array: np.ndarray, columns: int, name: str) -> tuple[np.ndarray, bool]:
    value = np.asarray(array, dtype=np.float32)
    was_vector = value.ndim == 1
    if was_vector:
        value = value[None, :]
    if value.ndim != 2 or value.shape[1] != columns:
        raise ValueError(f"{name} must have shape [N,{columns}], got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    return value, was_vector


@dataclass
class BCPolicy:
    """Portable feed-forward arm-delta policy."""

    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]
    observation_mean: np.ndarray
    observation_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    action_low: np.ndarray
    action_high: np.ndarray
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if len(self.weights) != len(self.biases) or len(self.weights) < 1:
            raise ValueError("BCPolicy must contain matching weight and bias layers")
        expected_input = len(FEATURE_NAMES)
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            if weight.ndim != 2 or bias.shape != (weight.shape[1],):
                raise ValueError(f"Invalid layer {index} shapes")
            if weight.shape[0] != expected_input:
                raise ValueError(f"Layer {index} input dimension mismatch")
            expected_input = weight.shape[1]
        if expected_input != len(ACTION_NAMES):
            raise ValueError("Policy output dimension does not match arm contract")

    @property
    def observation_dimension(self) -> int:
        return len(FEATURE_NAMES)

    @property
    def action_dimension(self) -> int:
        return len(ACTION_NAMES)

    def predict(self, observations: np.ndarray, *, clip: bool = True) -> np.ndarray:
        x, was_vector = _as_2d(
            observations, self.observation_dimension, "observations"
        )
        value = np.clip((x - self.observation_mean) / self.observation_std, -10, 10)
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            value = value @ weight + bias
            if index + 1 < len(self.weights):
                value = np.maximum(value, 0.0)
        action = value * self.action_std + self.action_mean
        if clip:
            action = np.clip(action, self.action_low, self.action_high)
        action = action.astype(np.float32)
        return action[0] if was_vector else action

    def save(self, path: Path | str) -> Path:
        path = Path(path).expanduser()
        if path.suffix != ".npz":
            path.mkdir(parents=True, exist_ok=True)
            path = path / "model.npz"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "schema_version": np.asarray([MODEL_SCHEMA_VERSION], dtype=np.int32),
            "feature_names": np.asarray(FEATURE_NAMES),
            "action_names": np.asarray(ACTION_NAMES),
            "observation_mean": self.observation_mean.astype(np.float32),
            "observation_std": self.observation_std.astype(np.float32),
            "action_mean": self.action_mean.astype(np.float32),
            "action_std": self.action_std.astype(np.float32),
            "action_low": self.action_low.astype(np.float32),
            "action_high": self.action_high.astype(np.float32),
            "metadata_json": np.asarray(json.dumps(self.metadata, sort_keys=True)),
            "layer_count": np.asarray([len(self.weights)], dtype=np.int32),
        }
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            payload[f"weight_{index}"] = weight.astype(np.float32)
            payload[f"bias_{index}"] = bias.astype(np.float32)
        with path.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        return path.resolve()

    @classmethod
    def load(cls, path: Path | str) -> "BCPolicy":
        path = Path(path).expanduser()
        if path.is_dir():
            path = path / "model.npz"
        with np.load(path, allow_pickle=False) as archive:
            if int(archive["schema_version"][0]) != MODEL_SCHEMA_VERSION:
                raise ValueError("Unsupported BC model schema")
            if tuple(archive["feature_names"].astype(str)) != FEATURE_NAMES:
                raise ValueError("BC model feature contract mismatch")
            if tuple(archive["action_names"].astype(str)) != ACTION_NAMES:
                raise ValueError("BC model action contract mismatch")
            layer_count = int(archive["layer_count"][0])
            weights = tuple(
                np.asarray(archive[f"weight_{index}"], dtype=np.float32)
                for index in range(layer_count)
            )
            biases = tuple(
                np.asarray(archive[f"bias_{index}"], dtype=np.float32)
                for index in range(layer_count)
            )
            return cls(
                weights=weights,
                biases=biases,
                observation_mean=np.asarray(
                    archive["observation_mean"], dtype=np.float32
                ),
                observation_std=np.asarray(
                    archive["observation_std"], dtype=np.float32
                ),
                action_mean=np.asarray(archive["action_mean"], dtype=np.float32),
                action_std=np.asarray(archive["action_std"], dtype=np.float32),
                action_low=np.asarray(archive["action_low"], dtype=np.float32),
                action_high=np.asarray(archive["action_high"], dtype=np.float32),
                metadata=json.loads(str(archive["metadata_json"])),
            )


def _forward(
    x: np.ndarray,
    weights: Sequence[np.ndarray],
    biases: Sequence[np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    activations = [x]
    preactivations: list[np.ndarray] = []
    value = x
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        pre = value @ weight + bias
        preactivations.append(pre)
        value = np.maximum(pre, 0.0) if index + 1 < len(weights) else pre
        activations.append(value)
    return value, activations, preactivations


def _metrics(
    truth: np.ndarray, prediction: np.ndarray, prefix: str = ""
) -> dict[str, Any]:
    error = prediction - truth
    absolute = np.abs(error)
    key = f"{prefix}_" if prefix else ""
    return {
        f"{key}samples": int(truth.shape[0]),
        f"{key}rmse_rad": float(np.sqrt(np.mean(error**2))),
        f"{key}mae_rad": float(np.mean(absolute)),
        f"{key}p95_abs_error_rad": float(np.quantile(absolute, 0.95)),
        f"{key}max_abs_error_rad": float(np.max(absolute)),
        f"{key}per_joint_rmse_rad": {
            name: float(value)
            for name, value in zip(
                ACTION_NAMES, np.sqrt(np.mean(error**2, axis=0)), strict=True
            )
        },
    }


def evaluate_bc_policy(
    policy: BCPolicy,
    data: Mapping[str, np.ndarray],
    *,
    split: int = 2,
) -> dict[str, Any]:
    validate_bc_dataset(data)
    mask = np.asarray(data["split"]) == split
    if not np.any(mask):
        raise ValueError(f"Requested split {split} has no samples")
    truth = np.asarray(data["actions"])[mask]
    prediction = policy.predict(np.asarray(data["observations"])[mask])
    result = _metrics(truth, prediction)
    zero = np.zeros_like(truth)
    result["zero_action_baseline_rmse_rad"] = float(
        np.sqrt(np.mean((truth - zero) ** 2))
    )
    phase = np.asarray(data["phase_id"])[mask]
    result["per_phase"] = {}
    for phase_id, phase_name in enumerate(PHASE_NAMES):
        phase_mask = phase == phase_id
        if np.any(phase_mask):
            result["per_phase"][phase_name] = _metrics(
                truth[phase_mask], prediction[phase_mask]
            )
    result["metric_scope"] = "offline one-step 100 ms arm-delta prediction"
    result["physical_task_success_rate"] = None
    return result


def train_bc_policy(
    data: Mapping[str, np.ndarray],
    *,
    hidden_sizes: Sequence[int] = (128, 128),
    epochs: int = 100,
    batch_size: int = 256,
    learning_rate: float = 1.0e-3,
    weight_decay: float = 1.0e-5,
    patience: int = 15,
    seed: int = 73,
) -> tuple[BCPolicy, dict[str, Any]]:
    """Train a weighted ReLU MLP with Adam using only NumPy."""
    validate_bc_dataset(data)
    if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
        raise ValueError("hidden_sizes must contain positive dimensions")
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    observations = np.asarray(data["observations"], dtype=np.float32)
    actions = np.asarray(data["actions"], dtype=np.float32)
    split = np.asarray(data["split"])
    train_indices = np.flatnonzero(split == 0)
    validation_indices = np.flatnonzero(split == 1)
    if train_indices.size == 0 or validation_indices.size == 0:
        raise ValueError("Training and validation splits must both be non-empty")
    sample_weights = np.asarray(data["sample_weights"], dtype=np.float32)

    x_mean = observations[train_indices].mean(axis=0)
    x_std = observations[train_indices].std(axis=0)
    x_std[x_std < 1.0e-6] = 1.0
    y_mean = actions[train_indices].mean(axis=0)
    y_std = actions[train_indices].std(axis=0)
    y_std[y_std < 1.0e-4] = 1.0e-4
    x = np.clip((observations - x_mean) / x_std, -10.0, 10.0).astype(np.float32)
    y = ((actions - y_mean) / y_std).astype(np.float32)

    rng = np.random.default_rng(seed)
    dimensions = (x.shape[1], *tuple(hidden_sizes), y.shape[1])
    weights = [
        (rng.standard_normal((source, target)) * np.sqrt(2.0 / source)).astype(
            np.float32
        )
        for source, target in zip(dimensions[:-1], dimensions[1:], strict=True)
    ]
    biases = [np.zeros(target, dtype=np.float32) for target in dimensions[1:]]
    parameters = [item for pair in zip(weights, biases, strict=True) for item in pair]
    first_moment = [np.zeros_like(parameter) for parameter in parameters]
    second_moment = [np.zeros_like(parameter) for parameter in parameters]
    adam_step = 0
    best_loss = float("inf")
    best_weights: list[np.ndarray] | None = None
    best_biases: list[np.ndarray] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        order = rng.permutation(train_indices)
        epoch_loss_sum = 0.0
        epoch_weight_sum = 0.0
        for start in range(0, order.size, batch_size):
            batch = order[start : start + batch_size]
            prediction, activations, preactivations = _forward(
                x[batch], weights, biases
            )
            row_weight = sample_weights[batch]
            denominator = float(row_weight.sum() * y.shape[1])
            error = prediction - y[batch]
            loss = float(np.sum(row_weight[:, None] * error**2) / denominator)
            epoch_loss_sum += loss * float(row_weight.sum())
            epoch_weight_sum += float(row_weight.sum())
            gradient = (2.0 * row_weight[:, None] / denominator) * error
            weight_gradients: list[np.ndarray] = [np.empty_like(w) for w in weights]
            bias_gradients: list[np.ndarray] = [np.empty_like(b) for b in biases]
            for layer in range(len(weights) - 1, -1, -1):
                weight_gradients[layer] = (
                    activations[layer].T @ gradient
                    + weight_decay * weights[layer]
                )
                bias_gradients[layer] = gradient.sum(axis=0)
                if layer:
                    gradient = gradient @ weights[layer].T
                    gradient = gradient * (preactivations[layer - 1] > 0)

            gradients = [
                item
                for pair in zip(weight_gradients, bias_gradients, strict=True)
                for item in pair
            ]
            adam_step += 1
            for index, (parameter, gradient_value) in enumerate(
                zip(parameters, gradients, strict=True)
            ):
                first_moment[index] = (
                    0.9 * first_moment[index] + 0.1 * gradient_value
                )
                second_moment[index] = (
                    0.999 * second_moment[index] + 0.001 * gradient_value**2
                )
                corrected_first = first_moment[index] / (1.0 - 0.9**adam_step)
                corrected_second = second_moment[index] / (1.0 - 0.999**adam_step)
                parameter -= learning_rate * corrected_first / (
                    np.sqrt(corrected_second) + 1.0e-8
                )

        validation_normalized, _, _ = _forward(
            x[validation_indices], weights, biases
        )
        validation_prediction = validation_normalized * y_std + y_mean
        validation_loss = float(
            np.sqrt(
                np.mean(
                    (validation_prediction - actions[validation_indices]) ** 2
                )
            )
        )
        history.append(
            {
                "epoch": epoch,
                "weighted_train_normalized_mse": epoch_loss_sum
                / max(epoch_weight_sum, 1.0e-12),
                "validation_rmse_rad": validation_loss,
            }
        )
        if validation_loss < best_loss - 1.0e-7:
            best_loss = validation_loss
            best_weights = [weight.copy() for weight in weights]
            best_biases = [bias.copy() for bias in biases]
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_weights is None or best_biases is None:
        raise RuntimeError("BC training did not produce a checkpoint")
    train_actions = actions[train_indices]
    low = np.quantile(train_actions, 0.001, axis=0).astype(np.float32)
    high = np.quantile(train_actions, 0.999, axis=0).astype(np.float32)
    margin = np.maximum(0.01, 0.1 * (high - low))
    policy = BCPolicy(
        weights=tuple(best_weights),
        biases=tuple(best_biases),
        observation_mean=x_mean.astype(np.float32),
        observation_std=x_std.astype(np.float32),
        action_mean=y_mean.astype(np.float32),
        action_std=y_std.astype(np.float32),
        action_low=(low - margin).astype(np.float32),
        action_high=(high + margin).astype(np.float32),
        metadata={
            "schema_version": MODEL_SCHEMA_VERSION,
            "algorithm": "weighted_numpy_mlp_behavior_cloning",
            "hidden_sizes": list(hidden_sizes),
            "best_validation_rmse_rad": best_loss,
            "epochs_completed": len(history),
            "seed": seed,
            "action_semantics": "100 ms future arm joint-position delta in radians",
            "robot_command_capable": False,
            "deployment_approved": False,
        },
    )
    report = {
        "training": policy.metadata,
        "history": history,
        "validation": evaluate_bc_policy(policy, data, split=1),
        "test": evaluate_bc_policy(policy, data, split=2),
    }
    return policy, report
