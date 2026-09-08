"""CPU-only learning utilities for the G1 hybrid manipulation controller.

This package deliberately imports neither Isaac Lab nor the Unitree SDK.  It
contains portable dataset, DAgger, policy-adapter, and comparison primitives
that can be exercised with recorded arrays or small CPU test environments.
"""

from .comparison import compare_offline, compare_rollouts
from .dagger import BetaSchedule, DAggerDataset, collect_dagger_iteration
from .policies import NumpyRidgePolicy, load_policy, predict_batch

__all__ = [
    "BetaSchedule",
    "DAggerDataset",
    "NumpyRidgePolicy",
    "collect_dagger_iteration",
    "compare_offline",
    "compare_rollouts",
    "load_policy",
    "predict_batch",
]
