"""CPU-only tests for SceneSpec input to the offline DMP/IK planner."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pytest

from hybrid_control import (
    SCENE_FRAME,
    SCENE_SCHEMA_VERSION,
    SceneSpec,
    SceneValidation,
    nominal_training_scene,
)
from scripts.build_dmp_ik_plan import (
    DEFAULT_CUP_CENTER_M,
    SceneInputRejectedError,
    parse_args,
    resolve_cup_input,
)


def _args(
    *,
    scene_json: Path | None = None,
    cup_x: float | None = None,
    cup_y: float | None = None,
    cup_z: float | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        scene_json=scene_json,
        cup_x=cup_x,
        cup_y=cup_y,
        cup_z=cup_z,
    )


def _write_scene(tmp_path: Path, **changes: object) -> Path:
    values = nominal_training_scene().to_dict()
    values.update(changes)
    destination = tmp_path / "scene.json"
    SceneSpec(**values).save(destination)
    return destination


def test_scene_contract_symbols_are_exported_from_package() -> None:
    assert SCENE_SCHEMA_VERSION == 1
    assert SCENE_FRAME == "base_stabilized"
    assert SceneSpec is not None
    assert SceneValidation is not None
    assert nominal_training_scene().frame == SCENE_FRAME


def test_manual_defaults_and_partial_override_remain_supported() -> None:
    cup, provenance = resolve_cup_input(_args())
    assert cup == DEFAULT_CUP_CENTER_M
    assert provenance["input_mode"] == "manual_cup_center"
    assert provenance["default_center_components_used"] == ["x", "y", "z"]

    cup, provenance = resolve_cup_input(_args(cup_x=0.425))
    assert cup == (0.425, DEFAULT_CUP_CENTER_M[1], DEFAULT_CUP_CENTER_M[2])
    assert provenance["default_center_components_used"] == ["y", "z"]


def test_valid_scene_uses_derived_center_and_records_provenance(
    tmp_path: Path,
) -> None:
    scene_path = _write_scene(tmp_path)
    expected_hash = hashlib.sha256(scene_path.read_bytes()).hexdigest()

    cup, provenance = resolve_cup_input(_args(scene_json=scene_path))

    assert cup == pytest.approx((0.430, 0.0275, 0.1175))
    assert cup != pytest.approx((0.430, 0.0275, 0.230))
    assert provenance["input_mode"] == "scene_spec"
    assert provenance["scene_json_sha256"] == expected_hash
    assert provenance["scene_schema_version"] == SCENE_SCHEMA_VERSION
    assert provenance["calibration_id"] == "simulation_ground_truth"
    assert provenance["cup_lid_base_stabilized_m"] == [0.430, 0.0275, 0.230]
    assert provenance["cup_center_derivation"] == (
        "upright_lid_minus_half_cup_height"
    )
    assert provenance["validation"]["valid"] is True
    assert provenance["quality"]["depth_age_s"] == pytest.approx(0.03)


@pytest.mark.parametrize(
    ("changes", "expected_reason"),
    (
        (
            {"calibration_id": "provisional single-pose translation"},
            "extrinsic_calibration_not_independently_validated",
        ),
        ({"depth_age_s": 0.50}, "stale_depth"),
        (
            {"cup_lid_xyz_m": (0.478, 0.030, 0.230)},
            "cup_outside_fixed_waist_reach_staging",
        ),
    ),
)
def test_invalid_scene_is_rejected_before_ik(
    tmp_path: Path,
    changes: dict[str, object],
    expected_reason: str,
) -> None:
    scene_path = _write_scene(tmp_path, **changes)
    with pytest.raises(SceneInputRejectedError, match=expected_reason):
        resolve_cup_input(_args(scene_json=scene_path))


def test_scene_without_upright_assumption_cannot_supply_a_center(
    tmp_path: Path,
) -> None:
    scene_path = _write_scene(tmp_path, cup_upright_assumed=False)
    with pytest.raises(ValueError, match="upright-cup assumption"):
        resolve_cup_input(_args(scene_json=scene_path))


def test_scene_and_manual_coordinates_are_ambiguous_and_rejected(
    tmp_path: Path,
) -> None:
    scene_path = _write_scene(tmp_path)
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_cup_input(_args(scene_json=scene_path, cup_y=0.02))

    with pytest.raises(SystemExit) as error:
        parse_args(
            (
                "--scene-json",
                str(scene_path),
                "--cup-x",
                "0.43",
                "--output",
                str(tmp_path / "plan.npz"),
            )
        )
    assert error.value.code == 2


def test_ik_stability_options_are_explicit_and_default_compatible(
    tmp_path: Path,
) -> None:
    default = parse_args(("--output", str(tmp_path / "default.npz")))
    assert default.orientation_weight == pytest.approx(0.12)
    assert default.continuity_weight == pytest.approx(0.02)
    assert default.reference_weight == pytest.approx(0.004)
    assert default.max_joint_step is None

    tuned = parse_args(
        (
            "--output",
            str(tmp_path / "tuned.npz"),
            "--orientation-weight",
            "0.3",
            "--continuity-weight",
            "0.1",
            "--reference-weight",
            "0.01",
            "--max-joint-step",
            "0.08",
        )
    )
    assert tuned.orientation_weight == pytest.approx(0.3)
    assert tuned.continuity_weight == pytest.approx(0.1)
    assert tuned.reference_weight == pytest.approx(0.01)
    assert tuned.max_joint_step == pytest.approx(0.08)
