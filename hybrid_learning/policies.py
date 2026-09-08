"""Portable CPU policy adapters used by DAgger and comparison tools."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


RIDGE_SCHEMA = "g1-numpy-ridge-policy-v1"


@runtime_checkable
class PredictPolicy(Protocol):
    def predict(self, observations: np.ndarray) -> Any:
        """Return one action per observation."""


def as_numpy(value: Any) -> np.ndarray:
    """Convert NumPy, CPU/GPU torch-like, or array-like values to NumPy."""

    if isinstance(value, tuple):
        # Stable-Baselines predict() returns (actions, recurrent_state).
        value = value[0]
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _as_observation_batch(observations: Any) -> tuple[np.ndarray, bool]:
    values = np.asarray(observations, dtype=np.float32)
    was_single = values.ndim == 1
    if was_single:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError(f"observations must be [N,D] or [D], got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("observations contain NaN or infinity")
    return values, was_single


def predict_batch(policy: Any, observations: Any) -> np.ndarray:
    """Call a BC/IK/residual policy through a small common contract.

    Objects may expose ``predict(batch)`` or be directly callable.  Torch
    tensors are converted without importing torch, keeping this module usable
    in the system Python environment.
    """

    values, _ = _as_observation_batch(observations)
    if hasattr(policy, "predict"):
        prediction = policy.predict(values)
    elif callable(policy):
        prediction = policy(values)
    else:
        raise TypeError("policy must be callable or expose predict(observations)")
    actions = as_numpy(prediction).astype(np.float32, copy=False)
    if actions.ndim == 1:
        if len(values) != 1:
            raise ValueError(
                f"policy returned one action for a batch of {len(values)} observations"
            )
        actions = actions[None, :]
    if actions.ndim != 2 or len(actions) != len(values):
        raise ValueError(
            f"policy output must be [N,A]; observations={values.shape}, actions={actions.shape}"
        )
    if not np.isfinite(actions).all():
        raise ValueError("policy returned NaN or infinity")
    return actions


@dataclass
class NumpyRidgePolicy:
    """Standardized multi-output ridge regressor with portable NPZ storage.

    This intentionally simple learner is the CPU-safe reference implementation
    for DAgger plumbing.  A nonlinear ``BCPolicy`` can consume the aggregated
    NPZ later through the same observations/actions contract.
    """

    observation_mean: np.ndarray
    observation_scale: np.ndarray
    coefficients: np.ndarray
    action_low: np.ndarray | None = None
    action_high: np.ndarray | None = None

    @property
    def observation_dim(self) -> int:
        return int(self.observation_mean.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.coefficients.shape[1])

    @classmethod
    def fit(
        cls,
        observations: Any,
        actions: Any,
        *,
        sample_weight: Any | None = None,
        l2: float = 1.0e-4,
        action_low: Any | None = None,
        action_high: Any | None = None,
    ) -> "NumpyRidgePolicy":
        x, _ = _as_observation_batch(observations)
        y = np.asarray(actions, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        if y.ndim != 2 or len(y) != len(x):
            raise ValueError(f"actions must be [N,A], got {y.shape} for {x.shape}")
        if len(x) < 1 or not np.isfinite(y).all():
            raise ValueError("training arrays must be non-empty and finite")
        if not np.isfinite(l2) or l2 < 0.0:
            raise ValueError("l2 must be finite and non-negative")

        x64 = x.astype(np.float64)
        mean = x64.mean(axis=0)
        scale = x64.std(axis=0)
        scale[scale < 1.0e-8] = 1.0
        design = np.concatenate(
            ((x64 - mean) / scale, np.ones((len(x64), 1))), axis=1
        )
        if sample_weight is None:
            weights = np.ones(len(x64), dtype=np.float64)
        else:
            weights = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if len(weights) != len(x64) or not np.isfinite(weights).all():
                raise ValueError("sample_weight must be a finite length-N array")
            if np.any(weights < 0.0) or not np.any(weights > 0.0):
                raise ValueError("sample_weight must be non-negative with positive mass")
        root_weight = np.sqrt(weights)[:, None]
        weighted_x = design * root_weight
        weighted_y = y * root_weight
        regularizer = np.eye(design.shape[1], dtype=np.float64) * float(l2)
        regularizer[-1, -1] = 0.0  # never penalize the intercept
        lhs = weighted_x.T @ weighted_x + regularizer
        rhs = weighted_x.T @ weighted_y
        try:
            coefficients = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            coefficients = np.linalg.pinv(lhs) @ rhs

        low = None if action_low is None else np.broadcast_to(
            np.asarray(action_low, dtype=np.float32), (y.shape[1],)
        ).copy()
        high = None if action_high is None else np.broadcast_to(
            np.asarray(action_high, dtype=np.float32), (y.shape[1],)
        ).copy()
        if (low is None) != (high is None):
            raise ValueError("action_low and action_high must be supplied together")
        if low is not None and np.any(low > high):
            raise ValueError("action_low exceeds action_high")
        return cls(
            observation_mean=mean.astype(np.float32),
            observation_scale=scale.astype(np.float32),
            coefficients=coefficients.astype(np.float32),
            action_low=low,
            action_high=high,
        )

    def predict(self, observations: Any) -> np.ndarray:
        x, was_single = _as_observation_batch(observations)
        if x.shape[1] != self.observation_dim:
            raise ValueError(
                f"policy expects {self.observation_dim} features, got {x.shape[1]}"
            )
        design = np.concatenate(
            ((x - self.observation_mean) / self.observation_scale,
             np.ones((len(x), 1), dtype=np.float32)),
            axis=1,
        )
        actions = design @ self.coefficients
        if self.action_low is not None:
            actions = np.clip(actions, self.action_low, self.action_high)
        actions = actions.astype(np.float32, copy=False)
        return actions[0] if was_single else actions

    def save(self, path: str | Path) -> Path:
        destination = Path(path).expanduser()
        if destination.suffix != ".npz":
            destination = destination.with_suffix(".npz")
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": np.asarray(RIDGE_SCHEMA),
            "observation_mean": self.observation_mean,
            "observation_scale": self.observation_scale,
            "coefficients": self.coefficients,
            "metadata_json": np.asarray(
                json.dumps(
                    {
                        "learner": "standardized_multioutput_ridge",
                        "observation_dim": self.observation_dim,
                        "action_dim": self.action_dim,
                    },
                    sort_keys=True,
                )
            ),
        }
        if self.action_low is not None:
            payload["action_low"] = self.action_low
            payload["action_high"] = self.action_high
        with destination.open("wb") as stream:
            np.savez_compressed(stream, **payload)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "NumpyRidgePolicy":
        source = Path(path).expanduser()
        with np.load(source, allow_pickle=False) as payload:
            schema = str(np.asarray(payload["schema_version"]).item())
            if schema != RIDGE_SCHEMA:
                raise ValueError(f"Unsupported ridge policy schema: {schema}")
            low = payload["action_low"].copy() if "action_low" in payload else None
            high = payload["action_high"].copy() if "action_high" in payload else None
            return cls(
                observation_mean=payload["observation_mean"].copy(),
                observation_scale=payload["observation_scale"].copy(),
                coefficients=payload["coefficients"].copy(),
                action_low=low,
                action_high=high,
            )


def _resolve_python_object(locator: str) -> Any:
    if ":" not in locator:
        raise ValueError("Python policy locator must be module:attribute")
    module_name, attribute_path = locator.split(":", 1)
    value: Any = importlib.import_module(module_name)
    for component in attribute_path.split("."):
        value = getattr(value, component)
    return value


def load_policy(specification: str) -> Any:
    """Load a policy without depending on a particular BC implementation.

    Supported forms:

    - ``npz:/path/policy.npz``: :class:`NumpyRidgePolicy`.
    - ``bc:/path/model``: forthcoming ``BCPolicy.load(path)`` adapter.
    - ``python:module:factory``: call a zero-argument factory.
    - ``python:module:loader::argument``: call a loader/factory with one string.
    """

    if specification.startswith("npz:"):
        return NumpyRidgePolicy.load(specification[4:])
    if specification.startswith("bc:"):
        # Prefer the CPU-only module root.  Importing the top-level Isaac Lab
        # package may register Gym tasks and is unnecessary for offline tools.
        module = None
        for module_name in (
            "learning.bc_policy",
            "g1_cup_hold_isaaclab.learning.bc_policy",
            "g1_cup_hold_isaaclab.learning.bc",
        ):
            try:
                module = importlib.import_module(module_name)
                break
            except ModuleNotFoundError:
                continue
        if module is None:
            raise ModuleNotFoundError("Could not import the project BCPolicy module")
        return module.BCPolicy.load(specification[3:])
    value = specification[7:] if specification.startswith("python:") else specification
    locator, separator, argument = value.partition("::")
    obj = _resolve_python_object(locator)
    if separator:
        if hasattr(obj, "load") and not callable(obj):
            obj = obj.load(argument)
        else:
            obj = obj(argument)
    elif not hasattr(obj, "predict") and callable(obj):
        obj = obj()
    if not hasattr(obj, "predict") and not callable(obj):
        raise TypeError(f"Loaded object from {specification!r} is not a policy")
    return obj
