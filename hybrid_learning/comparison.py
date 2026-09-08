"""Paired comparison of deterministic IK, BC, and hybrid residual policies."""

from __future__ import annotations

from collections import Counter
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .dagger import DAggerDataset, _default_observation_adapter, _reset_env, _step_env
from .policies import predict_batch


def _smoothness(actions: np.ndarray, episodes: np.ndarray, steps: np.ndarray) -> float:
    deltas: list[np.ndarray] = []
    for episode in sorted(set(episodes.astype(str))):
        indices = np.flatnonzero(episodes.astype(str) == episode)
        if len(indices) < 2:
            continue
        indices = indices[np.argsort(steps[indices], kind="stable")]
        deltas.append(np.diff(actions[indices], axis=0))
    if not deltas:
        return 0.0
    values = np.concatenate(deltas)
    return float(np.sqrt(np.square(values).mean()))


def compare_offline(
    dataset: DAggerDataset,
    methods: Mapping[str, Any],
    *,
    split: str | None = None,
    l2_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Compare methods on identical observations and oracle labels."""

    if len(methods) < 2:
        raise ValueError("at least two methods are required")
    if l2_tolerance <= 0.0:
        raise ValueError("l2_tolerance must be positive")
    mask = np.ones(len(dataset.observations), dtype=bool)
    if split is not None:
        mask = dataset.split.astype(str) == split
        if not np.any(mask):
            raise ValueError(f"dataset contains no samples in split {split!r}")
    observations = dataset.observations[mask]
    targets = dataset.actions[mask]
    episodes = dataset.episode_id[mask]
    steps = dataset.step_id[mask]
    results: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, policy in methods.items():
        started = time.perf_counter()
        actions = predict_batch(policy, observations)
        elapsed = time.perf_counter() - started
        if actions.shape != targets.shape:
            raise ValueError(
                f"method {name!r} returned {actions.shape}; expected {targets.shape}"
            )
        error = actions - targets
        l2 = np.linalg.norm(error, axis=1)
        predictions[name] = actions
        results[name] = {
            "samples": int(len(observations)),
            "mse": float(np.square(error).mean()),
            "rmse": float(np.sqrt(np.square(error).mean())),
            "mae": float(np.abs(error).mean()),
            "max_abs": float(np.abs(error).max()),
            "median_l2": float(np.median(l2)),
            "p95_l2": float(np.percentile(l2, 95.0)),
            "within_l2_tolerance_rate": float(np.mean(l2 <= l2_tolerance)),
            "action_delta_rms": _smoothness(actions, episodes, steps),
            "inference_ms_per_sample": 1000.0 * elapsed / max(len(observations), 1),
        }
    ranking = sorted(results, key=lambda name: (results[name]["rmse"], name))
    return {
        "mode": "paired_offline_oracle_labels",
        "split": split or "all",
        "samples": int(len(observations)),
        "observation_dim": dataset.observation_dim,
        "action_dim": dataset.action_dim,
        "l2_tolerance": l2_tolerance,
        "oracle_action_delta_rms": _smoothness(targets, episodes, steps),
        "methods": results,
        "ranking_by_rmse": ranking,
        "best_method": ranking[0],
    }


def _final_success(info: Mapping[str, Any]) -> bool:
    for key in ("success", "episode_success", "is_success"):
        if key in info:
            return bool(info[key])
    metrics = info.get("metrics")
    if isinstance(metrics, Mapping):
        return bool(metrics.get("success", False))
    return False


def compare_rollouts(
    environment_factory: Callable[[], Any],
    methods: Mapping[str, Any],
    *,
    seeds: Sequence[int],
    max_steps: int,
    observation_adapter: Callable[[Any], np.ndarray] = _default_observation_adapter,
) -> dict[str, Any]:
    """Run methods on paired seeds in a lightweight Gym-compatible environment."""

    if not seeds or max_steps <= 0:
        raise ValueError("seeds must be non-empty and max_steps positive")
    results: dict[str, Any] = {}
    for name, policy in methods.items():
        returns: list[float] = []
        lengths: list[int] = []
        successes = 0
        reasons: Counter[str] = Counter()
        inference_s = 0.0
        for seed in seeds:
            environment = environment_factory()
            observation, info = _reset_env(environment, int(seed))
            episode_return = 0.0
            final_info: dict[str, Any] = info
            step_count = 0
            for step_count in range(1, max_steps + 1):
                vector = observation_adapter(observation)
                started = time.perf_counter()
                action = predict_batch(policy, vector)[0]
                inference_s += time.perf_counter() - started
                observation, reward, done, info = _step_env(environment, action)
                final_info = info
                episode_return += reward
                if done:
                    break
            if hasattr(environment, "close"):
                environment.close()
            returns.append(episode_return)
            lengths.append(step_count)
            successes += int(_final_success(final_info))
            reason = str(final_info.get("terminal_reason", final_info.get("reason", "unknown")))
            reasons[reason] += 1
        results[name] = {
            "episodes": len(seeds),
            "successes": successes,
            "success_rate": successes / len(seeds),
            "mean_return": float(np.mean(returns)),
            "mean_episode_steps": float(np.mean(lengths)),
            "terminal_reasons": dict(sorted(reasons.items())),
            "inference_ms_per_step": 1000.0 * inference_s / max(sum(lengths), 1),
        }
    ranking = sorted(
        results,
        key=lambda name: (-results[name]["success_rate"], -results[name]["mean_return"], name),
    )
    return {
        "mode": "paired_cpu_rollouts",
        "seeds": [int(seed) for seed in seeds],
        "max_steps": max_steps,
        "methods": results,
        "ranking_by_success_then_return": ranking,
        "best_method": ranking[0],
    }
