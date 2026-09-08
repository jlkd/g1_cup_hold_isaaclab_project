"""Build and validate an offline behavior-cloning dataset.

The historical demonstrations contain joint telemetry and a derived 100 ms
future joint-position target, but no synchronized cup pose.  Their scene
coordinates are therefore tagged ``scene_pose_observed=0``.  Simulator oracle
and future perception-synchronized exports can use the same feature contract
with that mask set to one.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = 1
ARM_START = 15
ARM_STOP = 29
ARM_JOINT_NAMES = (
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
)
RAW_BOUNDARIES = (
    "approach",
    "contact",
    "bilateral_hold",
    "lift_start",
    "lift_apex",
    "release",
)
PHASE_NAMES = (
    "approach_to_contact",
    "contact_to_bilateral_hold",
    "bilateral_hold_to_lift_start",
    "lift_to_lower_start",
    "lower_to_release",
)
FEATURE_NAMES = (
    *(f"q_{name}_rad" for name in ARM_JOINT_NAMES),
    *(f"dq_{name}_rad_s" for name in ARM_JOINT_NAMES),
    "cup_lid_x_base_stabilized_m",
    "cup_lid_y_base_stabilized_m",
    "cup_lid_z_base_stabilized_m",
    "cup_center_x_base_stabilized_m",
    "cup_center_y_base_stabilized_m",
    "cup_center_z_base_stabilized_m",
    "table_top_z_base_stabilized_m",
    "cup_mass_kg",
    "scene_pose_observed",
    "target_confidence",
    "depth_age_s",
    "depth_valid_fraction",
    *(f"phase_{name}" for name in PHASE_NAMES),
    "phase_progress",
    "task_progress",
    *(f"previous_delta_{name}_rad" for name in ARM_JOINT_NAMES),
)
ACTION_NAMES = tuple(f"delta_{name}_rad_at_0p1s" for name in ARM_JOINT_NAMES)
SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class HistoricScene:
    """Best current static-scene estimate for the demonstrations.

    These numbers are context, not per-frame measurements.  The observation
    mask remains zero for all historical demonstration rows.
    """

    cup_lid_xyz_m: tuple[float, float, float] = (0.478, 0.030, 0.230)
    cup_height_m: float = 0.225
    table_top_z_m: float = 0.005

    @property
    def cup_center_xyz_m(self) -> tuple[float, float, float]:
        x, y, z = self.cup_lid_xyz_m
        return (x, y, z - 0.5 * self.cup_height_m)


def compose_observation(
    *,
    q_arm_rad: Sequence[float],
    dq_arm_rad_s: Sequence[float],
    cup_lid_xyz_base_stabilized_m: Sequence[float],
    cup_center_xyz_base_stabilized_m: Sequence[float],
    table_top_z_base_stabilized_m: float,
    cup_mass_kg: float,
    scene_pose_observed: bool,
    target_confidence: float,
    depth_age_s: float,
    depth_valid_fraction: float,
    phase_id: int,
    phase_progress: float,
    task_progress: float,
    previous_action: Sequence[float] | None = None,
) -> np.ndarray:
    """Compose one canonical observation from simulation or perception data."""
    q = np.asarray(q_arm_rad, dtype=np.float32)
    dq = np.asarray(dq_arm_rad_s, dtype=np.float32)
    lid = np.asarray(cup_lid_xyz_base_stabilized_m, dtype=np.float32)
    center = np.asarray(cup_center_xyz_base_stabilized_m, dtype=np.float32)
    previous = np.zeros(len(ACTION_NAMES), dtype=np.float32)
    if previous_action is not None:
        previous = np.asarray(previous_action, dtype=np.float32)
    if q.shape != (14,) or dq.shape != (14,) or previous.shape != (14,):
        raise ValueError("q, dq, and previous_action must each contain 14 arm joints")
    if lid.shape != (3,) or center.shape != (3,):
        raise ValueError("Cup lid and center coordinates must each contain XYZ")
    if not 0 <= phase_id < len(PHASE_NAMES):
        raise ValueError(f"phase_id must be in [0,{len(PHASE_NAMES) - 1}]")
    one_hot = np.eye(len(PHASE_NAMES), dtype=np.float32)[phase_id]
    observation = np.concatenate(
        (
            q,
            dq,
            lid,
            center,
            np.asarray(
                (
                    table_top_z_base_stabilized_m,
                    cup_mass_kg,
                    float(scene_pose_observed),
                    target_confidence,
                    depth_age_s,
                    depth_valid_fraction,
                ),
                dtype=np.float32,
            ),
            one_hot,
            np.asarray((phase_progress, task_progress), dtype=np.float32),
            previous,
        )
    )
    if observation.shape != (len(FEATURE_NAMES),) or not np.isfinite(
        observation
    ).all():
        raise ValueError("Composed observation is non-finite or has the wrong size")
    return observation


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_index(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _split_episode_paths(
    episode_paths: Sequence[str], seed: int
) -> dict[str, int]:
    paths = sorted(set(episode_paths))
    if len(paths) < 3:
        raise ValueError("At least three episodes are required for disjoint splits")
    rng = np.random.default_rng(seed)
    shuffled = [paths[index] for index in rng.permutation(len(paths))]
    validation_count = max(1, int(round(0.15 * len(paths))))
    test_count = max(1, int(round(0.15 * len(paths))))
    if validation_count + test_count >= len(paths):
        validation_count = test_count = 1
    result: dict[str, int] = {}
    for path in shuffled[:test_count]:
        result[path] = 2
    for path in shuffled[test_count : test_count + validation_count]:
        result[path] = 1
    for path in shuffled[test_count + validation_count :]:
        result[path] = 0
    return result


def _phase_coordinates(
    times_ns: np.ndarray, boundary_times_ns: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if boundary_times_ns.shape != (6,) or np.any(np.diff(boundary_times_ns) <= 0):
        raise ValueError("Phase boundaries must be six strictly increasing timestamps")
    phase = np.searchsorted(boundary_times_ns[1:], times_ns, side="right")
    phase = np.clip(phase, 0, len(PHASE_NAMES) - 1).astype(np.int16)
    start = boundary_times_ns[phase]
    stop = boundary_times_ns[phase + 1]
    progress = np.clip((times_ns - start) / (stop - start), 0.0, 1.0)
    task_progress = np.clip(
        (times_ns - boundary_times_ns[0])
        / (boundary_times_ns[-1] - boundary_times_ns[0]),
        0.0,
        1.0,
    )
    return phase, progress.astype(np.float32), task_progress.astype(np.float32)


def _subsample(indices: np.ndarray, times_ns: np.ndarray, rate_hz: float) -> np.ndarray:
    if rate_hz <= 0:
        return indices
    interval = int(round(1.0e9 / rate_hz))
    kept: list[int] = []
    next_time = -1
    for index in indices.tolist():
        time = int(times_ns[index])
        if time >= next_time:
            kept.append(index)
            next_time = time + interval
    return np.asarray(kept, dtype=np.int64)


def _events_by_name(record: Mapping[str, Any]) -> np.ndarray:
    by_name = {
        str(event["raw_phase"]): int(event["host_monotonic_ns"])
        for event in record["canonical_events"]
    }
    missing = [name for name in RAW_BOUNDARIES if name not in by_name]
    if missing:
        raise ValueError(f"Episode lacks phase boundaries: {missing}")
    return np.asarray([by_name[name] for name in RAW_BOUNDARIES], dtype=np.int64)


def _episode_arrays(
    episode_path: Path,
    record: Mapping[str, Any],
    scene: HistoricScene,
    rate_hz: float,
) -> dict[str, np.ndarray]:
    boundaries = _events_by_name(record)
    with np.load(episode_path / "trajectory.npz", allow_pickle=False) as trajectory:
        names = tuple(trajectory["joint_names29"].astype(str))
        if names[ARM_START:ARM_STOP] != ARM_JOINT_NAMES:
            raise ValueError(f"{episode_path}: arm joint order does not match contract")
        times = np.asarray(trajectory["host_monotonic_ns"], dtype=np.int64)
        q = np.asarray(trajectory["q29"][:, ARM_START:ARM_STOP], dtype=np.float32)
        dq = np.asarray(trajectory["dq29"][:, ARM_START:ARM_STOP], dtype=np.float32)
        target = np.asarray(
            trajectory["target_q29"][:, ARM_START:ARM_STOP], dtype=np.float32
        )
        valid = np.asarray(trajectory["target_valid"], dtype=bool)

    finite = (
        np.isfinite(q).all(axis=1)
        & np.isfinite(dq).all(axis=1)
        & np.isfinite(target).all(axis=1)
    )
    in_task = (times >= boundaries[0]) & (times <= boundaries[-1])
    indices = np.flatnonzero(valid & finite & in_task)
    indices = _subsample(indices, times, rate_hz)
    if indices.size < 2:
        raise ValueError(f"{episode_path}: too few eligible behavior-cloning rows")

    selected_times = times[indices]
    phase, phase_progress, task_progress = _phase_coordinates(
        selected_times, boundaries
    )
    action = target[indices] - q[indices]
    previous_action = np.zeros_like(action)
    previous_action[1:] = action[:-1]
    one_hot = np.eye(len(PHASE_NAMES), dtype=np.float32)[phase]
    count = indices.size
    scene_block = np.tile(
        np.asarray(
            (
                *scene.cup_lid_xyz_m,
                *scene.cup_center_xyz_m,
                scene.table_top_z_m,
                float(record.get("cup_mass_kg") or 0.1547),
                0.0,  # historical pose is not synchronized to these rows
                0.0,  # no recorded detector confidence
                0.0,  # no recorded depth age
                0.0,  # no recorded valid-depth fraction
            ),
            dtype=np.float32,
        ),
        (count, 1),
    )
    observations = np.concatenate(
        (
            q[indices],
            dq[indices],
            scene_block,
            one_hot,
            phase_progress[:, None],
            task_progress[:, None],
            previous_action,
        ),
        axis=1,
    ).astype(np.float32)
    if observations.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("Internal BC feature count mismatch")
    return {
        "observations": observations,
        "actions": action.astype(np.float32),
        "phase_id": phase,
        "phase_progress": phase_progress,
        "task_progress": task_progress,
        "host_monotonic_ns": selected_times,
    }


def _balanced_phase_weights(phase_id: np.ndarray, split: np.ndarray) -> np.ndarray:
    weights = np.ones(phase_id.shape[0], dtype=np.float32)
    train = split == 0
    counts = np.bincount(phase_id[train], minlength=len(PHASE_NAMES)).astype(float)
    if np.any(counts == 0):
        raise ValueError("Training split does not cover every behavior phase")
    inverse = counts.sum() / (len(PHASE_NAMES) * counts)
    weights[:] = inverse[phase_id]
    weights /= np.mean(weights[train])
    return weights


def validate_bc_dataset(data: Mapping[str, np.ndarray]) -> None:
    required = {
        "observations",
        "actions",
        "split",
        "sample_weights",
        "phase_id",
        "episode_id",
        "feature_names",
        "action_names",
    }
    missing = required - set(data)
    if missing:
        raise ValueError(f"BC dataset is missing keys: {sorted(missing)}")
    observations = np.asarray(data["observations"])
    actions = np.asarray(data["actions"])
    if observations.ndim != 2 or observations.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected observations [N,{len(FEATURE_NAMES)}], got {observations.shape}"
        )
    if actions.shape != (observations.shape[0], len(ACTION_NAMES)):
        raise ValueError(
            f"Expected actions [N,{len(ACTION_NAMES)}], got {actions.shape}"
        )
    for name in ("split", "sample_weights", "phase_id", "episode_id"):
        if np.asarray(data[name]).shape != (observations.shape[0],):
            raise ValueError(f"{name} must have shape [N]")
    if tuple(np.asarray(data["feature_names"]).astype(str)) != FEATURE_NAMES:
        raise ValueError("Feature-name contract mismatch")
    if tuple(np.asarray(data["action_names"]).astype(str)) != ACTION_NAMES:
        raise ValueError("Action-name contract mismatch")
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError("BC observations/actions contain non-finite values")
    if not set(np.unique(data["split"]).tolist()).issubset({0, 1, 2}):
        raise ValueError("Split values must be 0=train, 1=validation, or 2=test")


def build_demo_dataset(
    expert_export: Path,
    *,
    trajectory_classes: Sequence[str] = ("nominal_success",),
    scene: HistoricScene = HistoricScene(),
    rate_hz: float = 20.0,
    seed: int = 73,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    expert_export = expert_export.expanduser().resolve()
    manifest = _read_json(expert_export / "dataset_manifest.json")
    source_root = Path(manifest["source_dataset"])
    records = [
        record
        for record in _read_index(expert_export / "index.jsonl")
        if record["trajectory_class"] in set(trajectory_classes)
    ]
    if not records:
        raise ValueError("No expert episodes match the selected trajectory classes")
    split_by_path = _split_episode_paths(
        [record["source_relative_path"] for record in records], seed
    )
    chunks: list[dict[str, np.ndarray]] = []
    episode_names: list[np.ndarray] = []
    trajectory_labels: list[np.ndarray] = []
    episode_ids: list[np.ndarray] = []
    split_values: list[np.ndarray] = []
    episode_manifest: list[dict[str, Any]] = []
    for episode_id, record in enumerate(records):
        relative = str(record["source_relative_path"])
        episode_path = source_root / relative
        arrays = _episode_arrays(episode_path, record, scene, rate_hz)
        chunks.append(arrays)
        count = arrays["actions"].shape[0]
        episode_names.append(np.full(count, relative))
        trajectory_labels.append(
            np.full(count, str(record["trajectory_class"]))
        )
        episode_ids.append(np.full(count, episode_id, dtype=np.int32))
        split_values.append(
            np.full(count, split_by_path[relative], dtype=np.int8)
        )
        episode_manifest.append(
            {
                "episode_id": episode_id,
                "source_relative_path": relative,
                "trajectory_class": record["trajectory_class"],
                "split": SPLIT_NAMES[split_by_path[relative]],
                "sample_count": count,
                "source_manifest_sha256": record["source_manifest_sha256"],
            }
        )

    data: dict[str, np.ndarray] = {
        key: np.concatenate([chunk[key] for chunk in chunks])
        for key in chunks[0]
    }
    data.update(
        {
            "schema_version": np.asarray([SCHEMA_VERSION], dtype=np.int32),
            "feature_names": np.asarray(FEATURE_NAMES),
            "action_names": np.asarray(ACTION_NAMES),
            "phase_names": np.asarray(PHASE_NAMES),
            "split_names": np.asarray(SPLIT_NAMES),
            "episode_id": np.concatenate(episode_ids),
            "episode_name": np.concatenate(episode_names),
            "trajectory_class": np.concatenate(trajectory_labels),
            "split": np.concatenate(split_values),
            "source_kind": np.full(
                sum(item.shape[0] for item in episode_ids), "real_demo"
            ),
        }
    )
    data["sample_weights"] = _balanced_phase_weights(
        data["phase_id"], data["split"]
    )
    validate_bc_dataset(data)
    split_counts = {
        SPLIT_NAMES[index]: int(np.count_nonzero(data["split"] == index))
        for index in range(3)
    }
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "source_export": str(expert_export),
        "source_dataset": str(source_root),
        "trajectory_classes": list(trajectory_classes),
        "sample_rate_hz": rate_hz,
        "future_action_horizon_s": 0.1,
        "observation_count": int(data["observations"].shape[0]),
        "observation_dimension": len(FEATURE_NAMES),
        "action_dimension": len(ACTION_NAMES),
        "split_counts": split_counts,
        "episode_split_is_disjoint": True,
        "episodes": episode_manifest,
        "historic_scene": {
            "cup_lid_xyz_base_stabilized_m": list(scene.cup_lid_xyz_m),
            "cup_center_xyz_base_stabilized_m": list(scene.cup_center_xyz_m),
            "cup_height_m": scene.cup_height_m,
            "table_top_z_base_stabilized_m": scene.table_top_z_m,
            "scene_pose_observed": False,
        },
        "limitations": [
            "Historical demonstrations have no synchronized YOLO/depth cup pose.",
            "Offline one-step BC accuracy is not a physical-task success rate.",
            "The output is a 100 ms arm joint-position delta, not torque or force.",
        ],
    }
    return data, metadata


def load_bc_dataset(path: Path | str) -> dict[str, np.ndarray]:
    """Load native BC or compatible DAgger/oracle NPZ data.

    DAgger stores named splits and ``weights``; the native BC export stores
    numeric splits and ``sample_weights``.  Normalizing those small schema
    differences here lets the nonlinear BC trainer consume an aggregated
    DAgger dataset directly.
    """
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "dataset.npz"
    with np.load(path, allow_pickle=False) as archive:
        data = {name: np.asarray(archive[name]) for name in archive.files}
    if "actions" not in data and "expert_actions" in data:
        data["actions"] = data["expert_actions"]
    row_count = int(np.asarray(data["observations"]).shape[0])
    if "sample_weights" not in data:
        data["sample_weights"] = np.asarray(
            data.get("weights", np.ones(row_count)), dtype=np.float32
        )
    split = np.asarray(data.get("split", np.zeros(row_count)))
    if split.dtype.kind in "USO":
        mapping = {
            "0": 0,
            "train": 0,
            "dagger": 0,
            "1": 1,
            "validation": 1,
            "val": 1,
            "2": 2,
            "test": 2,
        }
        try:
            split = np.asarray(
                [mapping[str(value)] for value in split], dtype=np.int8
            )
        except KeyError as error:
            raise ValueError(f"Unsupported named dataset split: {error.args[0]}")
    data["split"] = split.astype(np.int8)
    if "phase_id" not in data:
        feature_names = tuple(np.asarray(data["feature_names"]).astype(str))
        phase_columns = [
            feature_names.index(f"phase_{phase_name}")
            for phase_name in PHASE_NAMES
        ]
        data["phase_id"] = np.argmax(
            np.asarray(data["observations"])[:, phase_columns], axis=1
        ).astype(np.int16)
    if "episode_id" not in data:
        data["episode_id"] = np.arange(row_count, dtype=np.int64)
    validate_bc_dataset(data)
    return data


def merge_compatible_datasets(
    datasets: Sequence[Mapping[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Merge demo/oracle/DAgger datasets with the canonical numeric contract."""
    if not datasets:
        raise ValueError("At least one dataset is required")
    for data in datasets:
        validate_bc_dataset(data)
    row_keys = (
        "observations",
        "actions",
        "split",
        "sample_weights",
        "phase_id",
        "episode_id",
    )
    result = {
        key: np.concatenate([np.asarray(data[key]) for data in datasets])
        for key in row_keys
    }
    result.update(
        {
            "schema_version": np.asarray([SCHEMA_VERSION], dtype=np.int32),
            "feature_names": np.asarray(FEATURE_NAMES),
            "action_names": np.asarray(ACTION_NAMES),
            "phase_names": np.asarray(PHASE_NAMES),
            "split_names": np.asarray(SPLIT_NAMES),
        }
    )
    validate_bc_dataset(result)
    return result


def write_bc_dataset(
    output: Path | str,
    data: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    validate_bc_dataset(data)
    output = Path(output).expanduser().resolve()
    temporary = output.with_name(output.name + ".partial")
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Refusing to overwrite BC export: {output}")
        shutil.rmtree(output)
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        dataset_path = temporary / "dataset.npz"
        with dataset_path.open("wb") as stream:
            np.savez_compressed(stream, **data)
        written_metadata = dict(metadata)
        written_metadata["dataset_sha256"] = _sha256(dataset_path)
        (temporary / "manifest.json").write_text(
            json.dumps(written_metadata, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return output
