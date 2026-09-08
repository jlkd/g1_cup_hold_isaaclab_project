#!/usr/bin/env python3
"""Build a non-destructive, phase-corrected expert-data index and motion prior.

The source recorder archive is treated as immutable evidence.  This script
verifies every source manifest, classifies episodes, maps the historically
misnamed raw ``lift_apex`` marker to the canonical ``lower_start`` boundary,
and creates robust phase-aligned waist/arm priors for simulation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path.home() / "g1_expert_data/reach_hold_lift"
DEFAULT_OUTPUT = PROJECT_ROOT / "assets/generated/expert_dataset_v2"

RAW_PHASES = (
    "approach",
    "contact",
    "bilateral_hold",
    "lift_start",
    "lift_apex",
    "release",
)
CANONICAL_PHASES = (
    "approach",
    "contact",
    "bilateral_hold",
    "lift_start",
    "lower_start",
    "release",
)
RAW_TO_CANONICAL = dict(zip(RAW_PHASES, CANONICAL_PHASES, strict=True))
SEGMENT_KNOTS = 64
CONTROLLED_START = 12
CONTROLLED_STOP = 29
ARM_START_IN_CONTROLLED = 3
WAIST_TABLE_CLEARANCE_INTERVAL_M = (0.25, 0.31)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_events(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _episode_number(path: Path) -> int | None:
    match = re.match(r"episode_(\d+)", path.name)
    return int(match.group(1)) if match else None


def _verify_source_episode(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    required = {
        "samples.jsonl",
        "events.jsonl",
        "trajectory.npz",
        "metadata.json",
        "manifest.json",
    }
    present = {item.name for item in path.iterdir() if item.is_file()}
    missing = required - present
    if missing:
        raise ValueError(f"{path}: missing required files {sorted(missing)}")

    manifest = _read_json(path / "manifest.json")
    for name, expected in manifest["files"].items():
        candidate = path / name
        if candidate.stat().st_size != int(expected["bytes"]):
            raise ValueError(f"{candidate}: manifest byte count mismatch")
        if _sha256(candidate) != expected["sha256"]:
            raise ValueError(f"{candidate}: manifest SHA-256 mismatch")

    metadata = _read_json(path / "metadata.json")
    events = _read_events(path / "events.jsonl")
    with np.load(path / "trajectory.npz", allow_pickle=False) as trajectory:
        rows = int(trajectory["q29"].shape[0])
        if trajectory["q29"].shape != (rows, 29):
            raise ValueError(f"{path}: invalid q29 shape")
        if int(metadata["validation"]["sample_count"]) != rows:
            raise ValueError(f"{path}: metadata/trajectory row mismatch")
        if not np.isfinite(trajectory["q29"]).all():
            raise ValueError(f"{path}: non-finite joint positions")
    return metadata, events


def _phase_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if event.get("event") == "phase"]


def _notes(metadata: dict[str, Any]) -> str:
    values = (
        str(metadata.get("operator_notes_at_start") or "").strip(),
        str(metadata.get("operator_notes") or "").strip(),
    )
    return " | ".join(dict.fromkeys(value for value in values if value))


def _failure_stage(text: str) -> str | None:
    lowered = text.lower()
    if "approach failure" in lowered:
        return "approach"
    if "contact failure" in lowered:
        return "contact"
    if "bilateral hold failure" in lowered:
        return "bilateral_hold"
    if "lift start failure" in lowered:
        return "lift_start"
    if "lift apex failure" in lowered:
        # The operator used this marker for the downward/put-back transition.
        return "lower_start"
    return None


def classify_episode(
    path: Path,
    metadata: dict[str, Any],
    events: list[dict[str, Any]],
) -> tuple[str, str | None, list[str]]:
    """Return trajectory class, normalized failure stage, and phase issues."""
    notes = _notes(metadata)
    lowered = f"{path.name} {notes}".lower()
    outcome = str(metadata.get("outcome") or "unlabeled").lower()
    phases = [event["phase"] for event in _phase_events(events)]
    phase_issues: list[str] = []
    duplicates = sorted(name for name, count in Counter(phases).items() if count > 1)
    if duplicates:
        phase_issues.append("duplicate:" + ",".join(duplicates))
    missing = [name for name in RAW_PHASES if name not in phases]
    if missing:
        phase_issues.append("missing:" + ",".join(missing))

    if outcome == "smoke_test":
        return "smoke_test", None, phase_issues
    if outcome == "failure":
        return "failure", _failure_stage(notes), phase_issues
    if "pose_unknown" in lowered or "position unknown" in lowered:
        return "pose_unknown", None, phase_issues
    if "lifting distance is slightly lower" in lowered:
        return "low_lift_success", None, phase_issues
    if outcome == "success" and not phases:
        return "unphased_success", None, phase_issues
    if outcome == "success" and duplicates:
        return "phase_ambiguous", None, phase_issues
    if outcome == "success" and phases == list(RAW_PHASES):
        return "nominal_success", None, phase_issues
    return "unlabeled", None, phase_issues


def _canonical_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for event in _phase_events(events):
        raw = str(event["phase"])
        result.append(
            {
                "raw_phase": raw,
                "canonical_boundary": RAW_TO_CANONICAL.get(raw, raw),
                "host_monotonic_ns": int(event["host_monotonic_ns"]),
                "correction_rule": (
                    "raw_lift_apex_meant_lower_start_v1"
                    if raw == "lift_apex"
                    else "identity"
                ),
            }
        )
    return result


def _index_record(
    source_root: Path,
    episode: Path,
    metadata: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    trajectory_class, failure_stage, phase_issues = classify_episode(
        episode, metadata, events
    )
    canonical_events = _canonical_events(events)
    return {
        "source_relative_path": str(episode.relative_to(source_root)),
        "session": episode.parent.name,
        "episode_directory": episode.name,
        "episode_number": _episode_number(episode),
        "metadata_episode_name": metadata.get("episode_name"),
        "outcome": metadata.get("outcome"),
        "trajectory_class": trajectory_class,
        "failure_stage": failure_stage,
        "operator_notes_at_start": metadata.get("operator_notes_at_start", ""),
        "operator_notes": metadata.get("operator_notes", ""),
        "cup_state": metadata.get("cup_state_at_stop", metadata.get("cup_state")),
        "cup_mass_kg": metadata.get(
            "cup_mass_kg_at_stop", metadata.get("cup_mass_kg")
        ),
        "sample_count": metadata.get("validation", {}).get("sample_count"),
        "duration_s": metadata.get("validation", {}).get("duration_s"),
        "telemetry_validation": metadata.get("validation", {}).get("status"),
        "telemetry_warnings": metadata.get("validation", {}).get("warnings", []),
        "phase_issues": phase_issues,
        "canonical_events": canonical_events,
        "eligible_for_nominal_prior": trajectory_class == "nominal_success",
        "eligible_for_low_lift_prior": trajectory_class == "low_lift_success",
        "waist_front_to_table_near_edge": {
            "exact_m": None,
            "interval_m": list(WAIST_TABLE_CLEARANCE_INTERVAL_M),
            "source": "user_reported_session_range",
        },
        "source_manifest_sha256": _sha256(episode / "manifest.json"),
        "source_metadata_sha256": _sha256(episode / "metadata.json"),
    }


def _unique_phase_times(events: list[dict[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for event in _phase_events(events):
        result.setdefault(str(event["phase"]), int(event["host_monotonic_ns"]))
    return result


def _resample_episode_segments(
    episode: Path,
    events: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    phase_times = _unique_phase_times(events)
    if set(phase_times) != set(RAW_PHASES):
        raise ValueError(f"{episode}: prior source lacks a unique complete phase sequence")
    with np.load(episode / "trajectory.npz", allow_pickle=False) as trajectory:
        times = np.asarray(trajectory["host_monotonic_ns"], dtype=np.int64)
        q29 = np.asarray(trajectory["q29"], dtype=np.float64)
        names29 = trajectory["joint_names29"].astype(str).tolist()
    q17 = q29[:, CONTROLLED_START:CONTROLLED_STOP]
    phase_q = []
    for phase in RAW_PHASES:
        index = int(np.argmin(np.abs(times - phase_times[phase])))
        phase_q.append(q17[index])

    segments = []
    durations = []
    for start_phase, end_phase in zip(RAW_PHASES, RAW_PHASES[1:]):
        start = phase_times[start_phase]
        end = phase_times[end_phase]
        if end <= start:
            raise ValueError(f"{episode}: non-positive {start_phase}->{end_phase} duration")
        query = np.linspace(start, end, SEGMENT_KNOTS, dtype=np.float64)
        segment = np.stack(
            [np.interp(query, times, q17[:, joint]) for joint in range(q17.shape[1])],
            axis=-1,
        )
        segments.append(segment)
        durations.append((end - start) / 1.0e9)
    return (
        np.asarray(phase_q, dtype=np.float64),
        np.asarray(segments, dtype=np.float64),
        np.asarray(durations, dtype=np.float64),
        names29[CONTROLLED_START:CONTROLLED_STOP],
    )


def _aggregate_prior(
    source_root: Path,
    records: list[dict[str, Any]],
    class_name: str,
) -> dict[str, Any] | None:
    selected = [record for record in records if record["trajectory_class"] == class_name]
    if not selected:
        return None
    phase_values = []
    segment_values = []
    durations = []
    joint_names = None
    source_episodes = []
    for record in selected:
        episode = source_root / record["source_relative_path"]
        events = _read_events(episode / "events.jsonl")
        phase_q, segments, episode_durations, names = _resample_episode_segments(
            episode, events
        )
        if joint_names is None:
            joint_names = names
        elif names != joint_names:
            raise ValueError(f"{episode}: controlled joint order changed")
        phase_values.append(phase_q)
        segment_values.append(segments)
        durations.append(episode_durations)
        source_episodes.append(record["source_relative_path"])

    phase_array = np.asarray(phase_values)
    segment_array = np.asarray(segment_values)
    duration_array = np.asarray(durations)
    phase_median = np.median(phase_array, axis=0)
    segment_median = np.median(segment_array, axis=0)
    duration_median = np.median(duration_array, axis=0)
    return {
        "joint_names17": joint_names,
        "source_episodes": source_episodes,
        "phase_q17_median": phase_median,
        "phase_q17_mad": np.median(np.abs(phase_array - phase_median), axis=0),
        "segment_q17_median": segment_median,
        "segment_q17_mad": np.median(
            np.abs(segment_array - segment_median), axis=0
        ),
        "segment_duration_s_median": duration_median,
        "segment_duration_s_mad": np.median(
            np.abs(duration_array - duration_median), axis=0
        ),
    }


def _write_prior_npz(path: Path, priors: dict[str, dict[str, Any] | None]) -> None:
    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray([2], dtype=np.int32),
        "raw_phase_names": np.asarray(RAW_PHASES),
        "canonical_phase_names": np.asarray(CANONICAL_PHASES),
        "segment_knots": np.asarray([SEGMENT_KNOTS], dtype=np.int32),
        "waist_table_clearance_interval_m": np.asarray(
            WAIST_TABLE_CLEARANCE_INTERVAL_M, dtype=np.float32
        ),
    }
    for prefix, prior in priors.items():
        if prior is None:
            continue
        q17 = prior["phase_q17_median"]
        segments17 = prior["segment_q17_median"]
        payload.update(
            {
                f"{prefix}_joint_names17": np.asarray(prior["joint_names17"]),
                f"{prefix}_joint_names14": np.asarray(
                    prior["joint_names17"][ARM_START_IN_CONTROLLED:]
                ),
                f"{prefix}_source_episodes": np.asarray(prior["source_episodes"]),
                f"{prefix}_phase_q17_median": q17.astype(np.float32),
                f"{prefix}_phase_q17_mad": prior["phase_q17_mad"].astype(np.float32),
                f"{prefix}_phase_q14_median": q17[
                    :, ARM_START_IN_CONTROLLED:
                ].astype(np.float32),
                f"{prefix}_segment_q17_median": segments17.astype(np.float32),
                f"{prefix}_segment_q17_mad": prior["segment_q17_mad"].astype(
                    np.float32
                ),
                f"{prefix}_segment_q14_median": segments17[
                    :, :, ARM_START_IN_CONTROLLED:
                ].astype(np.float32),
                f"{prefix}_segment_duration_s_median": prior[
                    "segment_duration_s_median"
                ].astype(np.float32),
                f"{prefix}_segment_duration_s_mad": prior[
                    "segment_duration_s_mad"
                ].astype(np.float32),
            }
        )
    with path.open("wb") as stream:
        np.savez_compressed(stream, **payload)


def build_export(source_root: Path, output: Path) -> dict[str, Any]:
    source_root = source_root.expanduser().resolve()
    output = output.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Source dataset does not exist: {source_root}")
    if output == source_root or source_root in output.parents:
        raise ValueError("Output must not be inside the immutable source dataset")
    if output.exists() or output.with_name(output.name + ".partial").exists():
        raise FileExistsError(f"Refusing to overwrite existing export: {output}")

    episodes = sorted(source_root.glob("session_*/episode_*"))
    if not episodes:
        raise ValueError(f"No finalized episodes found under {source_root}")
    records = []
    for episode in episodes:
        metadata, events = _verify_source_episode(episode)
        records.append(_index_record(source_root, episode, metadata, events))

    priors = {
        "nominal": _aggregate_prior(source_root, records, "nominal_success"),
        "low_lift": _aggregate_prior(source_root, records, "low_lift_success"),
    }
    counts = Counter(record["trajectory_class"] for record in records)
    manifest = {
        "schema_version": 2,
        "source_dataset": str(source_root),
        "source_episode_count": len(records),
        "trajectory_class_counts": dict(sorted(counts.items())),
        "phase_semantics": {
            "raw_order": list(RAW_PHASES),
            "canonical_order": list(CANONICAL_PHASES),
            "correction": {
                "raw_phase": "lift_apex",
                "canonical_boundary": "lower_start",
                "reason": "operator used Lift Apex while beginning downward put-back",
            },
        },
        "waist_front_to_table_near_edge": {
            "exact_m": None,
            "interval_m": list(WAIST_TABLE_CLEARANCE_INTERVAL_M),
            "use": "simulation domain randomization only",
        },
        "policy_contract": {
            "expert_primary_action_joints": "arms 15-28 (14 joints)",
            "simulation_prior_joints": "waist 12-14 plus arms 15-28 (17 joints)",
            "tau_est_is_action": False,
            "raw_ddq_available": False,
        },
        "prior_sources": {
            name: [] if prior is None else prior["source_episodes"]
            for name, prior in priors.items()
        },
    }

    temporary = output.with_name(output.name + ".partial")
    temporary.mkdir(parents=True)
    try:
        with (temporary / "index.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        _write_prior_npz(temporary / "expert_motion_prior.npz", priors)
        (temporary / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        file_hashes = {
            name: {
                "sha256": _sha256(temporary / name),
                "bytes": (temporary / name).stat().st_size,
            }
            for name in ("index.jsonl", "expert_motion_prior.npz", "dataset_manifest.json")
        }
        (temporary / "export_manifest.json").write_text(
            json.dumps({"schema_version": 2, "files": file_hashes}, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="verify and classify the source without writing an export",
    )
    args = parser.parse_args()
    if args.validate_only:
        records = []
        for episode in sorted(args.source.expanduser().glob("session_*/episode_*")):
            metadata, events = _verify_source_episode(episode)
            records.append(classify_episode(episode, metadata, events)[0])
        print(json.dumps(dict(sorted(Counter(records).items())), indent=2))
        return
    manifest = build_export(args.source, args.output)
    print(json.dumps(manifest["trajectory_class_counts"], indent=2))
    print(f"Wrote immutable-source-derived export: {args.output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
