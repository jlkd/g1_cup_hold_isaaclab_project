# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluation-only expert task accepting absolute arm joint targets."""

from __future__ import annotations

import torch

from .g1_cup_expert_env import G1CupExpertEnv
from .g1_cup_hybrid_eval_env_cfg import G1CupHybridEvalEnvCfg


class G1CupHybridEvalEnv(G1CupExpertEnv):
    """Reuse the expert scene and metrics without PPO residual semantics.

    Each action is an absolute target in radians for the 14 joints declared by
    ``expert_reach_prior.json``.  The target is clamped only to Isaac's soft
    joint limits.  Waist targets remain zero and balance-controller-owned.
    This class publishes no Unitree command and exists only inside Isaac Lab.
    """

    cfg: G1CupHybridEvalEnvCfg

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if actions.shape != (self.num_envs, 14):
            raise ValueError(
                f"absolute arm targets must have shape ({self.num_envs},14), "
                f"got {tuple(actions.shape)}"
            )
        if not torch.isfinite(actions).all():
            raise ValueError("absolute arm targets contain NaN or infinity")
        self._previous_actions.copy_(self._actions)
        self._actions = actions.to(device=self.device, dtype=torch.float32)
        # Keep the inherited demonstration baseline for tracking reward and
        # diagnostics.  It is not added to or multiplied into the command.
        self._baseline = self._motion_prior()
        lower = self._robot.data.soft_joint_pos_limits.torch[
            :, self._joint_ids, 0
        ]
        upper = self._robot.data.soft_joint_pos_limits.torch[
            :, self._joint_ids, 1
        ]
        desired = torch.maximum(torch.minimum(self._actions, upper), lower)
        self._targets[:, self._joint_ids] = desired
        self._targets[:, self._waist_ids] = 0.0
