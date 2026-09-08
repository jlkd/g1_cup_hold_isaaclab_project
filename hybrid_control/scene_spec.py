"""Versioned perception-to-control scene contract for the G1 cup task.

The live dashboard estimates one point on the visible upper lid.  It does not
estimate a full six degree-of-freedom cup pose.  ``SceneSpec`` keeps that
distinction explicit, derives an upright-cup center only when requested, and
stores the quality fields needed to reject stale or uncertain observations.

This module is deliberately passive.  It contains no Unitree SDK, DDS, Isaac
Lab, or command-publishing imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCENE_SCHEMA_VERSION = 1
SCENE_FRAME = "base_stabilized"


def _vector3(value: Sequence[float], *, name: str) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite XYZ vector")
    return tuple(float(item) for item in array)


@dataclass(frozen=True)
class SceneValidation:
    """Result of checking whether a scene may enter manipulation planning."""

    valid: bool
    reasons: tuple[str, ...]
    cup_center_xyz_m: tuple[float, float, float]
    required_forward_reposition_m: float


@dataclass(frozen=True)
class SceneSpec:
    """A single stable RGB-D/YOLO scene snapshot in SI units.

    ``cup_lid_xyz_m`` is the measured surface point emitted by the current
    dashboard.  ``cup_center_xyz_m`` is a geometric approximation for an
    upright cup, not another sensor measurement.
    """

    schema_version: int
    frame: str
    timestamp_unix_s: float
    cup_lid_xyz_m: tuple[float, float, float]
    cup_height_m: float
    cup_lower_diameter_m: float
    cup_upper_diameter_m: float
    cup_mass_kg: float
    table_top_z_m: float
    table_near_edge_x_m: float
    table_length_x_m: float
    table_width_y_m: float
    yolo_confidence: float
    depth_inlier_ratio: float
    depth_age_s: float
    waist_age_s: float
    xyz_std_m: tuple[float, float, float]
    calibration_id: str
    source: str
    cup_upright_assumed: bool = True
    scene_observed: bool = True

    def __post_init__(self) -> None:
        if self.schema_version != SCENE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported scene schema {self.schema_version}; "
                f"expected {SCENE_SCHEMA_VERSION}"
            )
        if self.frame != SCENE_FRAME:
            raise ValueError(f"SceneSpec frame must be {SCENE_FRAME!r}")
        object.__setattr__(
            self, "cup_lid_xyz_m", _vector3(self.cup_lid_xyz_m, name="cup_lid_xyz_m")
        )
        object.__setattr__(self, "xyz_std_m", _vector3(self.xyz_std_m, name="xyz_std_m"))
        positive = {
            "timestamp_unix_s": self.timestamp_unix_s,
            "cup_height_m": self.cup_height_m,
            "cup_lower_diameter_m": self.cup_lower_diameter_m,
            "cup_upper_diameter_m": self.cup_upper_diameter_m,
            "cup_mass_kg": self.cup_mass_kg,
            "table_length_x_m": self.table_length_x_m,
            "table_width_y_m": self.table_width_y_m,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("table_top_z_m", "table_near_edge_x_m"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        for name in ("yolo_confidence", "depth_inlier_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("depth_age_s", "waist_age_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if any(value < 0.0 for value in self.xyz_std_m):
            raise ValueError("xyz_std_m cannot be negative")

    @property
    def cup_center_xyz_m(self) -> tuple[float, float, float]:
        """Return the center of an upright, axis-aligned cup approximation."""
        if not self.cup_upright_assumed:
            raise ValueError("cannot derive center without an upright-cup assumption")
        x, y, lid_z = self.cup_lid_xyz_m
        return (x, y, lid_z - 0.5 * self.cup_height_m)

    @property
    def cup_bottom_z_m(self) -> float:
        return self.cup_lid_xyz_m[2] - self.cup_height_m

    def validate_for_manipulation(
        self,
        *,
        maximum_depth_age_s: float = 0.20,
        maximum_waist_age_s: float = 0.10,
        minimum_confidence: float = 0.70,
        minimum_inlier_ratio: float = 0.50,
        maximum_xyz_std_m: float = 0.020,
        maximum_table_height_error_m: float = 0.025,
        staging_cup_x_m: float = 0.430,
        reachable_cup_x_interval_m: tuple[float, float] = (0.405, 0.435),
    ) -> SceneValidation:
        """Check quality and fixed-waist reach staging.

        The X interval is intentionally conservative.  Offline Pinocchio
        reachability checks show that the demonstrated low bilateral hold is
        feasible near X=0.43 m, while X=0.478 m is not feasible with the waist
        fixed.  A farther cup therefore requests base repositioning; it must
        never be hidden by a bad IK solution.
        """
        reasons: list[str] = []
        if not self.scene_observed:
            reasons.append("scene_not_observed")
        if self.yolo_confidence < minimum_confidence:
            reasons.append("low_yolo_confidence")
        if self.depth_inlier_ratio < minimum_inlier_ratio:
            reasons.append("low_depth_inlier_ratio")
        if self.depth_age_s > maximum_depth_age_s:
            reasons.append("stale_depth")
        if self.waist_age_s > maximum_waist_age_s:
            reasons.append("stale_waist_state")
        if max(self.xyz_std_m) > maximum_xyz_std_m:
            reasons.append("coordinate_uncertainty_too_large")
        if not self.calibration_id or "provisional" in self.calibration_id.lower():
            reasons.append("extrinsic_calibration_not_independently_validated")

        center = self.cup_center_xyz_m
        expected_bottom = self.table_top_z_m
        if abs(self.cup_bottom_z_m - expected_bottom) > maximum_table_height_error_m:
            reasons.append("cup_bottom_table_plane_inconsistent")
        low_x, high_x = reachable_cup_x_interval_m
        if not low_x <= center[0] <= high_x:
            reasons.append("cup_outside_fixed_waist_reach_staging")
        reposition = center[0] - staging_cup_x_m
        return SceneValidation(
            valid=not reasons,
            reasons=tuple(reasons),
            cup_center_xyz_m=center,
            required_forward_reposition_m=float(reposition),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "SceneSpec":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_viewer_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        cup_mass_kg: float,
        table_top_z_m: float,
        table_near_edge_x_m: float,
        cup_height_m: float = 0.225,
        cup_lower_diameter_m: float = 0.070,
        cup_upper_diameter_m: float = 0.095,
        table_length_x_m: float = 0.55,
        table_width_y_m: float = 0.65,
        calibration_floor_std_m: float = 0.010,
        source: str = "g1_cup_coordinate_viewer",
    ) -> "SceneSpec":
        """Convert one live viewer payload without changing its semantics."""
        if not payload.get("stable") or not payload.get("localization_eligible"):
            raise ValueError("viewer target is not stable and localization-eligible")
        point = payload.get("point_base_stabilized_m")
        if point is None:
            raise ValueError("viewer payload has no base_stabilized metric point")
        target = payload.get("target") or {}
        projected = max(int(payload.get("projected_samples") or 0), 1)
        inliers = int(payload.get("inlier_samples") or 0)
        depth_mad = max(float(payload.get("depth_mad_m") or 0.0), 0.0)
        uncertainty = max(calibration_floor_std_m, 1.4826 * depth_mad)
        calibration_status = str(payload.get("stabilized_calibration_status") or "unknown")
        extrinsic_status = str(payload.get("extrinsic_status") or "unknown")
        return cls(
            schema_version=SCENE_SCHEMA_VERSION,
            frame=SCENE_FRAME,
            timestamp_unix_s=float(payload.get("timestamp_unix_s")),
            cup_lid_xyz_m=_vector3(point, name="point_base_stabilized_m"),
            cup_height_m=float(cup_height_m),
            cup_lower_diameter_m=float(cup_lower_diameter_m),
            cup_upper_diameter_m=float(cup_upper_diameter_m),
            cup_mass_kg=float(cup_mass_kg),
            table_top_z_m=float(table_top_z_m),
            table_near_edge_x_m=float(table_near_edge_x_m),
            table_length_x_m=float(table_length_x_m),
            table_width_y_m=float(table_width_y_m),
            yolo_confidence=float(target.get("confidence") or 0.0),
            depth_inlier_ratio=min(max(inliers / projected, 0.0), 1.0),
            depth_age_s=float(payload.get("depth_age_s") or math.inf),
            waist_age_s=float(payload.get("waist_age_s") or math.inf),
            xyz_std_m=(uncertainty, uncertainty, uncertainty),
            calibration_id=f"{calibration_status}: {extrinsic_status}",
            source=source,
            cup_upright_assumed=True,
            scene_observed=True,
        )


def nominal_training_scene(*, filled: bool = False) -> SceneSpec:
    """Return the measured-dimension, reachable staging scene used in sim."""
    return SceneSpec(
        schema_version=SCENE_SCHEMA_VERSION,
        frame=SCENE_FRAME,
        timestamp_unix_s=1.0,
        cup_lid_xyz_m=(0.430, 0.0275, 0.230),
        cup_height_m=0.225,
        cup_lower_diameter_m=0.070,
        cup_upper_diameter_m=0.095,
        cup_mass_kg=0.4491 if filled else 0.1547,
        table_top_z_m=0.005,
        table_near_edge_x_m=0.280,
        table_length_x_m=0.55,
        table_width_y_m=0.65,
        yolo_confidence=0.97,
        depth_inlier_ratio=0.90,
        depth_age_s=0.03,
        waist_age_s=0.01,
        xyz_std_m=(0.005, 0.005, 0.007),
        calibration_id="simulation_ground_truth",
        source="nominal_measured_scene",
        cup_upright_assumed=True,
        scene_observed=True,
    )


__all__ = [
    "SCENE_FRAME",
    "SCENE_SCHEMA_VERSION",
    "SceneSpec",
    "SceneValidation",
    "nominal_training_scene",
]
