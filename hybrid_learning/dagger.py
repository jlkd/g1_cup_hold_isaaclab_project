"""Dataset aggregation and CPU reference training for DAgger."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .policies import NumpyRidgePolicy, predict_batch


DATASET_SCHEMA = "g1-dagger-dataset-v1"


def _text_array(values: Any, length: int, default: str) -> np.ndarray:
    if values is None:
        return np.full(length, default, dtype=f"<U{max(1, len(default))}")
    array = np.asarray(values, dtype=str).reshape(-1)
    if len(array) != length:
        raise ValueError(f"expected {length} text values, got {len(array)}")
    return array


def _numeric_vector(
    values: Any, length: int, dtype: Any, default: float | int
) -> np.ndarray:
    if values is None:
        return np.full(length, default, dtype=dtype)
    array = np.asarray(values, dtype=dtype).reshape(-1)
    if len(array) != length:
        raise ValueError(f"expected {length} values, got {len(array)}")
    return array


@dataclass
class DAggerDataset:
    """Append-only in-memory aggregation buffer with a portable NPZ schema.

    ``actions`` are always oracle/expert labels. ``learner_actions`` records
    what the learner proposed, while ``executed_actions`` records the beta
    mixture (or safety-shield result) actually sent to the environment.
    """

    observations: np.ndarray
    actions: np.ndarray
    learner_actions: np.ndarray
    executed_actions: np.ndarray
    episode_id: np.ndarray
    step_id: np.ndarray
    iteration: np.ndarray
    beta: np.ndarray
    source: np.ndarray
    split: np.ndarray
    trajectory_class: np.ndarray
    weights: np.ndarray
    feature_names: tuple[str, ...] = ()
    action_names: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.observations = np.asarray(self.observations, dtype=np.float32)
        self.actions = np.asarray(self.actions, dtype=np.float32)
        self.learner_actions = np.asarray(self.learner_actions, dtype=np.float32)
        self.executed_actions = np.asarray(self.executed_actions, dtype=np.float32)
        if self.observations.ndim != 2 or self.actions.ndim != 2:
            raise ValueError("observations and actions must be rank-two arrays")
        count = len(self.observations)
        if len(self.actions) != count:
            raise ValueError("observations/actions length mismatch")
        expected_actions = self.actions.shape
        if self.learner_actions.shape != expected_actions:
            raise ValueError("learner_actions shape does not match actions")
        if self.executed_actions.shape != expected_actions:
            raise ValueError("executed_actions shape does not match actions")
        for name in (
            "episode_id",
            "step_id",
            "iteration",
            "beta",
            "source",
            "split",
            "trajectory_class",
            "weights",
        ):
            if len(np.asarray(getattr(self, name)).reshape(-1)) != count:
                raise ValueError(f"{name} length does not match observations")
        if not np.isfinite(self.observations).all() or not np.isfinite(self.actions).all():
            raise ValueError("oracle observations/actions contain NaN or infinity")
        for values, names, label in (
            (self.observations, self.feature_names, "feature_names"),
            (self.actions, self.action_names, "action_names"),
        ):
            if names and len(names) != values.shape[1]:
                raise ValueError(f"{label} does not match array width")

    @property
    def observation_dim(self) -> int:
        return int(self.observations.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    @classmethod
    def empty(
        cls,
        observation_dim: int,
        action_dim: int,
        *,
        feature_names: Iterable[str] = (),
        action_names: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> "DAggerDataset":
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("observation_dim and action_dim must be positive")
        empty_actions = np.empty((0, action_dim), dtype=np.float32)
        return cls(
            observations=np.empty((0, observation_dim), dtype=np.float32),
            actions=empty_actions.copy(),
            learner_actions=empty_actions.copy(),
            executed_actions=empty_actions.copy(),
            episode_id=np.empty(0, dtype="<U1"),
            step_id=np.empty(0, dtype=np.int64),
            iteration=np.empty(0, dtype=np.int32),
            beta=np.empty(0, dtype=np.float32),
            source=np.empty(0, dtype="<U1"),
            split=np.empty(0, dtype="<U1"),
            trajectory_class=np.empty(0, dtype="<U1"),
            weights=np.empty(0, dtype=np.float32),
            feature_names=tuple(feature_names),
            action_names=tuple(action_names),
            metadata={} if metadata is None else dict(metadata),
        )

    @classmethod
    def from_arrays(
        cls,
        observations: Any,
        actions: Any,
        *,
        learner_actions: Any | None = None,
        executed_actions: Any | None = None,
        episode_id: Any | None = None,
        step_id: Any | None = None,
        iteration: Any | None = None,
        beta: Any | None = None,
        source: Any | None = None,
        split: Any | None = None,
        trajectory_class: Any | None = None,
        weights: Any | None = None,
        feature_names: Iterable[str] = (),
        action_names: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> "DAggerDataset":
        x = np.asarray(observations, dtype=np.float32)
        y = np.asarray(actions, dtype=np.float32)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
            raise ValueError("observations/actions must be matching [N,D]/[N,A] arrays")
        count = len(x)
        nan_actions = np.full(y.shape, np.nan, dtype=np.float32)
        learner = nan_actions if learner_actions is None else np.asarray(
            learner_actions, dtype=np.float32
        )
        executed = y.copy() if executed_actions is None else np.asarray(
            executed_actions, dtype=np.float32
        )
        return cls(
            observations=x,
            actions=y,
            learner_actions=learner,
            executed_actions=executed,
            episode_id=_text_array(episode_id, count, "seed"),
            step_id=_numeric_vector(step_id, count, np.int64, 0),
            iteration=_numeric_vector(iteration, count, np.int32, -1),
            beta=_numeric_vector(beta, count, np.float32, 1.0),
            source=_text_array(source, count, "seed_dataset"),
            split=_text_array(split, count, "train"),
            trajectory_class=_text_array(trajectory_class, count, "unclassified"),
            weights=_numeric_vector(weights, count, np.float32, 1.0),
            feature_names=tuple(str(value) for value in feature_names),
            action_names=tuple(str(value) for value in action_names),
            metadata={} if metadata is None else dict(metadata),
        )

    def append(self, other: "DAggerDataset") -> None:
        if (self.observation_dim, self.action_dim) != (
            other.observation_dim,
            other.action_dim,
        ):
            raise ValueError("cannot append a dataset with a different contract")
        if self.feature_names and other.feature_names and self.feature_names != other.feature_names:
            raise ValueError("feature_names mismatch")
        if self.action_names and other.action_names and self.action_names != other.action_names:
            raise ValueError("action_names mismatch")
        if not self.feature_names:
            self.feature_names = other.feature_names
        if not self.action_names:
            self.action_names = other.action_names
        for name in (
            "observations",
            "actions",
            "learner_actions",
            "executed_actions",
            "episode_id",
            "step_id",
            "iteration",
            "beta",
            "source",
            "split",
            "trajectory_class",
            "weights",
        ):
            setattr(self, name, np.concatenate((getattr(self, name), getattr(other, name))))

    def training_mask(self) -> np.ndarray:
        return np.isin(self.split.astype(str), ("train", "dagger"))

    def fit_ridge(self, *, l2: float = 1.0e-4) -> NumpyRidgePolicy:
        mask = self.training_mask()
        if not np.any(mask):
            raise ValueError("dataset contains no train/dagger samples")
        return NumpyRidgePolicy.fit(
            self.observations[mask],
            self.actions[mask],
            sample_weight=self.weights[mask],
            l2=l2,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "schema_version": DATASET_SCHEMA,
            "samples": int(len(self.observations)),
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "iterations": sorted(set(int(value) for value in self.iteration)),
            "sources": {
                value: int(np.count_nonzero(self.source.astype(str) == value))
                for value in sorted(set(self.source.astype(str)))
            },
            "splits": {
                value: int(np.count_nonzero(self.split.astype(str) == value))
                for value in sorted(set(self.split.astype(str)))
            },
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path).expanduser()
        if destination.suffix != ".npz":
            destination = destination.with_suffix(".npz")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".partial")
        payload = {
            "schema_version": np.asarray(DATASET_SCHEMA),
            "observations": self.observations,
            "actions": self.actions,
            # Alias documents that actions are oracle labels while preserving
            # direct compatibility with the BC dataset contract.
            "expert_actions": self.actions,
            "learner_actions": self.learner_actions,
            "executed_actions": self.executed_actions,
            "episode_id": self.episode_id.astype(str),
            "step_id": self.step_id,
            "iteration": self.iteration,
            "beta": self.beta,
            "source": self.source.astype(str),
            "split": self.split.astype(str),
            "trajectory_class": self.trajectory_class.astype(str),
            "weights": self.weights,
            "sample_weights": self.weights,
            "feature_names": np.asarray(self.feature_names, dtype=str),
            "action_names": np.asarray(self.action_names, dtype=str),
            "metadata_json": np.asarray(json.dumps(self.metadata, sort_keys=True)),
        }
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        os.replace(temporary, destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "DAggerDataset":
        source_path = Path(path).expanduser()
        with np.load(source_path, allow_pickle=False) as payload:
            observations = payload["observations"].copy()
            action_key = "actions" if "actions" in payload else "expert_actions"
            actions = payload[action_key].copy()
            count = len(observations)
            metadata: dict[str, Any] = {}
            if "metadata_json" in payload:
                metadata = json.loads(str(np.asarray(payload["metadata_json"]).item()))

            def optional(name: str, default: Any) -> Any:
                return payload[name].copy() if name in payload else default

            split_values = optional("split", np.full(count, "train"))
            split_array = np.asarray(split_values)
            if split_array.dtype.kind not in "USO":
                split_mapping = {0: "train", 1: "validation", 2: "test"}
                try:
                    split_values = np.asarray(
                        [split_mapping[int(value)] for value in split_array]
                    )
                except KeyError as error:
                    raise ValueError(
                        f"Unsupported numeric dataset split: {error.args[0]}"
                    ) from error
            weight_values = optional(
                "weights",
                optional("sample_weights", np.ones(count)),
            )
            return cls.from_arrays(
                observations,
                actions,
                learner_actions=optional(
                    "learner_actions", np.full(actions.shape, np.nan, dtype=np.float32)
                ),
                executed_actions=optional("executed_actions", actions),
                episode_id=optional("episode_id", np.full(count, "seed")),
                step_id=optional("step_id", np.arange(count)),
                iteration=optional("iteration", np.full(count, -1)),
                beta=optional("beta", np.ones(count)),
                source=optional("source", np.full(count, "seed_dataset")),
                split=split_values,
                trajectory_class=optional(
                    "trajectory_class", np.full(count, "unclassified")
                ),
                weights=weight_values,
                feature_names=optional("feature_names", np.empty(0, dtype=str)),
                action_names=optional("action_names", np.empty(0, dtype=str)),
                metadata=metadata,
            )


@dataclass(frozen=True)
class BetaSchedule:
    start: float = 1.0
    decay: float = 0.5
    minimum: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.start <= 1.0:
            raise ValueError("beta start must be in [0,1]")
        if not 0.0 <= self.decay <= 1.0:
            raise ValueError("beta decay must be in [0,1]")
        if not 0.0 <= self.minimum <= self.start:
            raise ValueError("beta minimum must be in [0,start]")

    def value(self, iteration: int) -> float:
        if iteration < 0:
            raise ValueError("iteration must be non-negative")
        return max(self.minimum, self.start * self.decay**iteration)


def _default_observation_adapter(observation: Any) -> np.ndarray:
    if isinstance(observation, dict):
        if "policy" not in observation:
            raise ValueError("dict observation requires a 'policy' entry or custom adapter")
        observation = observation["policy"]
    values = np.asarray(observation, dtype=np.float32)
    if values.ndim == 2 and len(values) == 1:
        values = values[0]
    if values.ndim != 1:
        raise ValueError(f"single-environment observation must be [D], got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("environment observation contains NaN or infinity")
    return values


def _reset_env(environment: Any, seed: int) -> tuple[Any, dict[str, Any]]:
    try:
        result = environment.reset(seed=seed)
    except TypeError:
        result = environment.reset()
    if isinstance(result, tuple) and len(result) == 2:
        return result[0], dict(result[1] or {})
    return result, {}


def _step_env(environment: Any, action: np.ndarray) -> tuple[Any, float, bool, dict[str, Any]]:
    result = environment.step(action)
    if not isinstance(result, tuple):
        raise TypeError("environment.step must return a Gym-style tuple")
    if len(result) == 5:
        observation, reward, terminated, truncated, info = result
        done = bool(np.asarray(terminated).item() or np.asarray(truncated).item())
    elif len(result) == 4:
        observation, reward, done, info = result
        done = bool(np.asarray(done).item())
    else:
        raise ValueError("environment.step must return four or five values")
    return observation, float(np.asarray(reward).item()), done, dict(info or {})


def collect_dagger_iteration(
    environment: Any,
    expert_policy: Any,
    learner_policy: Any,
    *,
    iteration: int,
    episodes: int,
    max_steps: int,
    seed: int,
    beta: float,
    observation_adapter: Callable[[Any], np.ndarray] = _default_observation_adapter,
    safety_shield: Callable[[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]], Any]
    | None = None,
) -> tuple[DAggerDataset, dict[str, Any]]:
    """Visit learner states, query the expert there, and aggregate labels.

    The expert is queried on every visited state.  With probability ``beta``
    its action is executed; otherwise the learner action is executed.  An
    optional safety shield may replace the proposed execution action.  This
    collector is intended for simulation/offline CPU environments; physical
    execution requires an independently reviewed safety adapter.
    """

    if iteration < 0 or episodes <= 0 or max_steps <= 0:
        raise ValueError("iteration must be >=0 and episodes/max_steps positive")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0,1]")
    generator = np.random.default_rng(seed + 1_000_003 * iteration)
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, int]] = []
    returns: list[float] = []
    success_count = 0
    expert_execution_count = 0

    for episode in range(episodes):
        observation, info = _reset_env(environment, seed + episode)
        episode_return = 0.0
        episode_key = f"dagger_i{iteration:03d}_s{seed + episode:09d}"
        final_info: dict[str, Any] = info
        for step in range(max_steps):
            vector = observation_adapter(observation)
            learner_action = predict_batch(learner_policy, vector)[0]
            expert_action = predict_batch(expert_policy, vector)[0]
            if learner_action.shape != expert_action.shape:
                raise ValueError("learner and expert action dimensions differ")
            choose_expert = bool(generator.random() < beta)
            proposed = expert_action if choose_expert else learner_action
            expert_execution_count += int(choose_expert)
            executed = proposed
            if safety_shield is not None:
                executed = np.asarray(
                    safety_shield(vector, proposed.copy(), expert_action.copy(), info),
                    dtype=np.float32,
                )
            if executed.shape != expert_action.shape or not np.isfinite(executed).all():
                raise ValueError("safety/execution action has an invalid shape or value")
            records.append(
                (
                    vector.copy(),
                    expert_action.copy(),
                    learner_action.copy(),
                    executed.copy(),
                    episode_key,
                    step,
                )
            )
            observation, reward, done, info = _step_env(environment, executed)
            final_info = info
            episode_return += reward
            if done:
                break
        returns.append(episode_return)
        success_count += int(bool(final_info.get("success", False)))

    if not records:
        raise RuntimeError("DAgger collection produced no samples")
    observations = np.stack([record[0] for record in records])
    actions = np.stack([record[1] for record in records])
    learner_actions = np.stack([record[2] for record in records])
    executed_actions = np.stack([record[3] for record in records])
    count = len(records)
    batch = DAggerDataset.from_arrays(
        observations,
        actions,
        learner_actions=learner_actions,
        executed_actions=executed_actions,
        episode_id=[record[4] for record in records],
        step_id=[record[5] for record in records],
        iteration=np.full(count, iteration),
        beta=np.full(count, beta),
        source=np.full(count, "dagger_oracle"),
        split=np.full(count, "dagger"),
        trajectory_class=np.full(count, "dagger_rollout"),
    )
    metrics = {
        "iteration": iteration,
        "beta": beta,
        "episodes": episodes,
        "samples": count,
        "mean_return": float(np.mean(returns)),
        "success_rate": success_count / episodes,
        "expert_execution_fraction": expert_execution_count / count,
        "mean_learner_oracle_l2": float(
            np.linalg.norm(learner_actions - actions, axis=1).mean()
        ),
    }
    return batch, metrics
