#!/usr/bin/env python3
"""Create a focused, integrity-checked MuJoCo G1 cup-training handoff."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import tarfile
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILES = (
    "README.md",
    "SIM2SIM.md",
    "RECOVERY_COMPARISON.md",
    "MUJOCO_HANDOFF.md",
    "requirements-mujoco-lock.txt",
    "assets/build_assets.py",
    "assets/generated/g1_29dof_collidable.urdf",
    "assets/generated/expert_reach_prior.json",
    "assets/generated/dmp_ik_nominal_x0430.npz",
    "assets/generated/dmp_ik_nominal_x0430.json",
    "assets/generated/dmp_ik_retrieval_cem_robust_mu094.npz",
    "assets/generated/dmp_ik_retrieval_cem_material_robust.npz",
    "logs/mujoco_recovery_retrieval_material_v2/model.zip",
    "logs/mujoco_recovery_retrieval_material_v2/training_config.json",
    "logs/mujoco_recovery_retrieval_material_v3_safe/model.zip",
    "logs/mujoco_recovery_retrieval_material_v3_safe/training_config.json",
    "outputs/sim2sim/dmp_ik_plan_audit.json",
    "outputs/sim2sim/retrieval_contact_cem_robust_mu094.json",
    "outputs/sim2sim/retrieval_contact_cem_material_robust.json",
    "outputs/sim2sim/recovery_retrieval_material_v3_safe_final_comparison.json",
    "outputs/sim2sim/recovery_retrieval_material_v3_safe_jitter5mm_prefade.json",
    "outputs/sim2sim/recovery_retrieval_material_v4_comparison.json",
    "scripts/audit_dmp_ik_plan.py",
    "scripts/build_dmp_ik_plan.py",
    "scripts/calibrate_expert_prior.py",
    "scripts/compare_contact_path_plans.py",
    "scripts/compare_mujoco_recovery.py",
    "scripts/optimize_mujoco_contact_path.py",
    "scripts/package_mujoco_handoff.py",
    "scripts/play_mujoco_dmp.py",
    "scripts/play_mujoco_recovery.py",
    "scripts/run_material_friction_matrix.py",
    "scripts/run_sim2sim_matrix.py",
    "scripts/train_mujoco_recovery.py",
    "scripts/verify_mujoco_handoff.py",
    "tests/test_build_dmp_ik_plan_scene.py",
    "tests/test_contact_path_optimization.py",
    "tests/test_cup_conditioned_dmp.py",
    "tests/test_dual_arm_ik.py",
    "tests/test_material_friction.py",
    "tests/test_mujoco_recovery.py",
    "tests/test_scene_spec.py",
    "tests/test_sim2sim_pipeline.py",
)

PYTHON_DIRECTORIES = (
    "hybrid_control",
    "sim2sim",
)

DATA_DIRECTORIES = (
    "assets/generated/expert_dataset_v2",
    "outputs/sim2sim/retrieval_material_robust_eval_v1",
)

PACKAGE_VERSIONS = (
    "numpy",
    "scipy",
    "torch",
    "gymnasium",
    "mujoco",
    "stable-baselines3",
    "tensorboard",
    "tqdm",
    "rich",
    "cloudpickle",
    "glfw",
    "PyOpenGL",
    "absl-py",
    "etils",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(relative: str, package_root: Path) -> None:
    source = PROJECT_ROOT / relative
    if not source.is_file():
        raise FileNotFoundError(f"Required handoff file is missing: {source}")
    destination = package_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_filtered_directory(
    relative: str, package_root: Path, patterns: tuple[str, ...]
) -> None:
    source_root = PROJECT_ROOT / relative
    if not source_root.is_dir():
        raise FileNotFoundError(f"Required handoff directory is missing: {source_root}")
    copied = 0
    for pattern in patterns:
        for source in source_root.rglob(pattern):
            if "__pycache__" in source.parts or not source.is_file():
                continue
            destination = package_root / source.relative_to(PROJECT_ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            copied += 1
    if copied == 0:
        raise RuntimeError(f"No files selected from required directory: {source_root}")


def write_reference_environment(package_root: Path) -> None:
    versions: dict[str, str | None] = {}
    for name in PACKAGE_VERSIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    try:
        import torch

        versions["torch_runtime"] = torch.__version__
    except ImportError:
        versions["torch_runtime"] = None
    payload = {
        "schema_version": "g1-mujoco-handoff-environment-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_python": sys.version,
        "source_platform": platform.platform(),
        "source_machine": platform.machine(),
        "source_libc": platform.libc_ver(),
        "packages": versions,
        "runtime_notes": {
            "training_device": "cpu",
            "physics_hz": 120.0,
            "policy_hz": 20.0,
            "gpu_required": False,
            "isaac_lab_required": False,
            "physical_robot_deployment_approved": False,
        },
        "selected_result": {
            "nominal": "120/144",
            "recovery_v3": "143/144",
            "simulated_mass_gated": "144/144",
            "wide_jitter_recovery": "93/96",
            "wide_jitter_nominal": "96/96",
        },
    }
    destination = package_root / "REFERENCE_ENVIRONMENT.json"
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_manifest(package_root: Path) -> int:
    manifest = package_root / "MANIFEST.sha256"
    entries = []
    for path in sorted(package_root.rglob("*")):
        if path.is_file() and path != manifest:
            entries.append(f"{sha256(path)}  {path.relative_to(package_root)}")
    manifest.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return len(entries)


def build_archive(output: Path, unitree_license: Path) -> tuple[Path, Path, int]:
    output = output.expanduser().resolve()
    if not output.name.endswith(".tar.gz"):
        raise ValueError("Output must end in .tar.gz")
    checksum_path = output.with_name(output.name + ".sha256")
    if output.exists() or checksum_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing handoff: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    root_name = output.name.removesuffix(".tar.gz")

    with tempfile.TemporaryDirectory(prefix="g1_mujoco_handoff_") as temporary:
        package_root = Path(temporary) / root_name
        package_root.mkdir()
        for relative in FILES:
            copy_file(relative, package_root)
        for relative in PYTHON_DIRECTORIES:
            copy_filtered_directory(relative, package_root, ("*.py",))
        for relative in DATA_DIRECTORIES:
            copy_filtered_directory(relative, package_root, ("*.json", "*.jsonl", "*.npz"))
        copy_filtered_directory(
            "assets/generated/meshes", package_root, ("*.STL", "*.stl")
        )

        if not unitree_license.is_file():
            raise FileNotFoundError(f"Unitree mesh license is missing: {unitree_license}")
        license_destination = (
            package_root
            / "THIRD_PARTY_LICENSES/unitree_rl_gym_BSD-3-Clause.txt"
        )
        license_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(unitree_license, license_destination)

        write_reference_environment(package_root)
        file_count = write_manifest(package_root)
        with tarfile.open(output, "w:gz", compresslevel=9) as archive:
            archive.add(package_root, arcname=root_name, recursive=True)

    archive_digest = sha256(output)
    checksum_path.write_text(
        f"{archive_digest}  {output.name}\n", encoding="utf-8"
    )
    return output, checksum_path, file_count


def main() -> None:
    today = datetime.now().strftime("%Y%m%d")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            Path.home()
            / "Desktop"
            / f"g1_cup_hold_mujoco_handoff_{today}.tar.gz"
        ),
    )
    parser.add_argument(
        "--unitree-license",
        type=Path,
        default=Path.home() / "unitree_rl_gym/LICENSE",
    )
    args = parser.parse_args()
    archive, checksum, file_count = build_archive(
        args.output, args.unitree_license.expanduser().resolve()
    )
    print(f"ARCHIVE={archive}")
    print(f"CHECKSUM={checksum}")
    print(f"PACKAGED_FILES={file_count}")
    print(f"ARCHIVE_SHA256={sha256(archive)}")


if __name__ == "__main__":
    main()
