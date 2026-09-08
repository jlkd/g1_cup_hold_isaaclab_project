"""CPU-safe learning utilities for the G1 cup task.

This package deliberately has no Isaac Lab, DDS, or robot-command imports.
"""

from .bc_dataset import (
    ACTION_NAMES,
    FEATURE_NAMES,
    PHASE_NAMES,
    compose_observation,
    load_bc_dataset,
)
from .bc_policy import BCPolicy, train_bc_policy

__all__ = [
    "ACTION_NAMES",
    "BCPolicy",
    "FEATURE_NAMES",
    "PHASE_NAMES",
    "compose_observation",
    "load_bc_dataset",
    "train_bc_policy",
]
