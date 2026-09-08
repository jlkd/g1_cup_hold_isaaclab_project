#!/usr/bin/env python3
"""Verify integrity and compile/load the portable MuJoCo cup handoff."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest() -> int:
    manifest = PROJECT_ROOT / "MANIFEST.sha256"
    if not manifest.is_file():
        print("MANIFEST.sha256 is absent; skipping package-integrity check.")
        return 0
    checked = 0
    for line_number, raw in enumerate(manifest.read_text().splitlines(), start=1):
        if not raw or raw.startswith("#"):
            continue
        try:
            expected, relative = raw.split("  ", 1)
        except ValueError as exc:
            raise ValueError(f"Malformed manifest line {line_number}") from exc
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Manifest file is missing: {relative}")
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {relative}: expected {expected}, got {actual}"
            )
        checked += 1
    print(f"Integrity: OK ({checked} files)")
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-episode",
        action="store_true",
        help="run one complete selected Recovery episode after the fast checks",
    )
    args = parser.parse_args()

    verify_manifest()

    import gymnasium
    import mujoco
    import stable_baselines3
    import torch
    from stable_baselines3 import PPO

    from sim2sim.plan_audit import audit_plan
    from sim2sim.recovery_env import G1MujocoRecoveryEnv

    torch.set_num_threads(1)
    plan = PROJECT_ROOT / "assets/generated/dmp_ik_retrieval_cem_material_robust.npz"
    urdf = PROJECT_ROOT / "assets/generated/g1_29dof_collidable.urdf"
    checkpoint = (
        PROJECT_ROOT
        / "logs/mujoco_recovery_retrieval_material_v3_safe/model.zip"
    )
    report = audit_plan(plan, urdf)
    if not report["kinematic_gate_pass"]:
        raise RuntimeError(f"Plan audit failed: {report['violations']}")

    policy = PPO.load(checkpoint, device="cpu")
    if policy.observation_space.shape != (62,):
        raise RuntimeError("Selected checkpoint observation contract is not 62")
    if policy.action_space.shape != (14,):
        raise RuntimeError("Selected checkpoint action contract is not 14")

    env = G1MujocoRecoveryEnv(
        plan_path=plan,
        cup_mass_kg=0.1547,
        cup_jitter_m=0.0005,
        hand_cup_friction=0.80,
        residual_limit_rad=0.03,
        max_contact_penetration_m=0.006,
        evaluate_full_sequence=True,
        seed=27301,
    )
    observation, _ = env.reset(seed=27301)
    if observation.shape != (62,) or not np.isfinite(observation).all():
        raise RuntimeError("Recovery reset returned an invalid observation")

    if args.full_episode:
        terminated = truncated = False
        info = {}
        while not (terminated or truncated):
            action, _ = policy.predict(observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action)
        metrics = info["episode_metrics"]
        print(
            "Full episode: "
            f"success={int(metrics['success'])}, "
            f"sequence_completed={int(metrics['sequence_completed'])}, "
            f"max_lift={metrics['max_lift_m']:.4f} m, "
            f"max_hand_penetration="
            f"{1000.0 * metrics['max_hand_cup_penetration_m']:.2f} mm"
        )
    else:
        action, _ = policy.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, _ = env.step(action)
        if not np.isfinite(observation).all() or not np.isfinite(reward):
            raise RuntimeError("Recovery step returned a non-finite value")
        if terminated or truncated:
            raise RuntimeError("Recovery environment ended during its first step")
        print("Model compile, checkpoint load, reset, and one policy step: OK")
    env.close()

    print(
        "Versions: "
        f"Python {sys.version.split()[0]}, NumPy {np.__version__}, "
        f"MuJoCo {mujoco.__version__}, Gymnasium {gymnasium.__version__}, "
        f"SB3 {stable_baselines3.__version__}, Torch {torch.__version__}"
    )
    print(
        "Plan audit: OK; "
        f"max_velocity={report['global']['maximum_target_velocity_rad_s']:.3f} "
        "rad/s, "
        f"min_joint_margin={report['global']['minimum_position_margin_rad']:.3f} "
        "rad"
    )


if __name__ == "__main__":
    main()
