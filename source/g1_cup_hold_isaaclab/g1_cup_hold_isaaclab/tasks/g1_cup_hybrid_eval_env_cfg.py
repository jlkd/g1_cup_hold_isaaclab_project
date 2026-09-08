# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for absolute-joint-target hybrid-method evaluation."""

from __future__ import annotations

from pathlib import Path

from isaaclab.utils.configclass import configclass

from .g1_cup_expert_env_cfg import G1CupExpertEnvCfg


PROJECT_ROOT = Path(__file__).resolve().parents[4]
CUP_VARIANTS = {
    "empty": (
        PROJECT_ROOT / "assets/generated/measured_cup_empty.urdf",
        0.1547,
    ),
    "filled": (
        PROJECT_ROOT / "assets/generated/measured_cup_filled.urdf",
        0.4491,
    ),
}


@configclass
class G1CupHybridEvalEnvCfg(G1CupExpertEnvCfg):
    """Expert scene/reward with an absolute 14-arm target action contract."""

    action_space = 14
    action_contract = "absolute_arm_joint_position_target_rad"


def configure_cup_variant(
    cfg: G1CupHybridEvalEnvCfg, variant: str
) -> tuple[Path, float]:
    """Select one of the measured cup assets and return its path and mass.

    Only the two checked-in URDFs can be selected.  This keeps the simulator
    inertial model and the mass feature supplied to learned policies coupled.
    """

    if variant not in CUP_VARIANTS:
        choices = ", ".join(sorted(CUP_VARIANTS))
        raise ValueError(f"unknown cup variant {variant!r}; expected one of: {choices}")
    asset_path, mass_kg = CUP_VARIANTS[variant]
    if not asset_path.is_file():
        raise FileNotFoundError(f"measured cup asset is missing: {asset_path}")
    cfg.cup.spawn.asset_path = str(asset_path)
    return asset_path, mass_kg
