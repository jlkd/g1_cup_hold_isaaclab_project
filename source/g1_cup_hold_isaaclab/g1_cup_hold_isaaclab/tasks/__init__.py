# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registration for the G1 cup-holding task."""

import gymnasium as gym


gym.register(
    id="Isaac-G1-Cup-Hold-Residual-Direct-v0",
    entry_point=f"{__name__}.g1_cup_hold_env:G1CupHoldEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_cup_hold_env_cfg:G1CupHoldEnvCfg",
    },
)

gym.register(
    id="Isaac-G1-Cup-Expert-Reach-Direct-v0",
    entry_point=f"{__name__}.g1_cup_expert_env:G1CupExpertEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_cup_expert_env_cfg:G1CupExpertEnvCfg",
    },
)

gym.register(
    id="Isaac-G1-Cup-Hybrid-Eval-Direct-v0",
    entry_point=f"{__name__}.g1_cup_hybrid_eval_env:G1CupHybridEvalEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.g1_cup_hybrid_eval_env_cfg:G1CupHybridEvalEnvCfg"
        ),
    },
)
