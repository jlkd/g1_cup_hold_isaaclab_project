"""Portable absolute 14-arm joint-target plan contract."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = "g1-absolute-arm-joint-plan-v1"
ARM_JOINT_NAMES = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


@dataclass(frozen=True)
class AbsoluteJointTargetPlan:
    """Time-indexed absolute arm targets in the expert task joint order."""

    time_s: np.ndarray
    joint_targets_rad: np.ndarray
    joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        times = np.asarray(self.time_s, dtype=np.float64)
        targets = np.asarray(self.joint_targets_rad, dtype=np.float32)
        names = tuple(str(name) for name in self.joint_names)
        if times.ndim != 1 or len(times) < 2:
            raise ValueError("time_s must contain at least two samples")
        if targets.shape != (len(times), len(ARM_JOINT_NAMES)):
            raise ValueError(
                "joint_targets_rad must have shape [len(time_s),14]"
            )
        if names != ARM_JOINT_NAMES:
            raise ValueError("joint_names do not match the expert arm order")
        if not np.isfinite(times).all() or not np.isfinite(targets).all():
            raise ValueError("joint plan contains NaN or infinity")
        if times[0] < 0.0 or np.any(np.diff(times) <= 0.0):
            raise ValueError("time_s must be non-negative and strictly increasing")
        object.__setattr__(self, "time_s", times)
        object.__setattr__(self, "joint_targets_rad", targets)
        object.__setattr__(self, "joint_names", names)

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1])

    def sample(self, elapsed_s: Any) -> np.ndarray:
        """Linearly sample scalar or batched elapsed times, holding endpoints."""

        query = np.asarray(elapsed_s, dtype=np.float64)
        flat = np.clip(query.reshape(-1), self.time_s[0], self.time_s[-1])
        upper = np.searchsorted(self.time_s, flat, side="right")
        upper = np.clip(upper, 1, len(self.time_s) - 1)
        lower = upper - 1
        start = self.time_s[lower]
        stop = self.time_s[upper]
        fraction = ((flat - start) / (stop - start)).astype(np.float32)
        values = self.joint_targets_rad[lower] + fraction[:, None] * (
            self.joint_targets_rad[upper] - self.joint_targets_rad[lower]
        )
        result = values.reshape(query.shape + (len(ARM_JOINT_NAMES),))
        return result.astype(np.float32, copy=False)

    def save(self, path: str | Path) -> Path:
        destination = Path(path).expanduser()
        if destination.suffix != ".npz":
            destination = destination.with_suffix(".npz")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            np.savez_compressed(
                stream,
                schema_version=np.asarray(SCHEMA_VERSION),
                time_s=self.time_s,
                joint_targets_rad=self.joint_targets_rad,
                joint_names=np.asarray(self.joint_names),
                metadata_json=np.asarray(json.dumps(self.metadata, sort_keys=True)),
            )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "AbsoluteJointTargetPlan":
        source = Path(path).expanduser()
        with np.load(source, allow_pickle=False) as payload:
            schema = str(np.asarray(payload["schema_version"]).reshape(-1)[0])
            if schema != SCHEMA_VERSION:
                raise ValueError(f"Unsupported joint-plan schema: {schema}")
            metadata: dict[str, Any] = {}
            if "metadata_json" in payload:
                metadata = json.loads(
                    str(np.asarray(payload["metadata_json"]).item())
                )
            return cls(
                time_s=payload["time_s"].copy(),
                joint_targets_rad=payload["joint_targets_rad"].copy(),
                joint_names=tuple(payload["joint_names"].astype(str)),
                metadata=metadata,
            )
