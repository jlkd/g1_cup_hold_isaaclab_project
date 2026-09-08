"""MuJoCo Sim2Sim tools for the G1 bilateral cup task.

The package is deliberately independent of Isaac Lab and the Unitree SDK.  It
only consumes offline robot assets and absolute joint-target plans.
"""

from .mujoco_replay import MujocoReplayConfig, run_replay
from .plan_audit import audit_plan

__all__ = ("MujocoReplayConfig", "audit_plan", "run_replay")
