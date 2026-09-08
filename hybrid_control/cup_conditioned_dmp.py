"""Cup-conditioned bilateral Cartesian motion prior.

The real demonstrations currently contain arm joint trajectories, but no
synchronized cup pose.  ``expert_reach_prior.json`` already retargets their
relative hand motion to one measured cup pose and records collision-clearance
and placement repairs.  This module turns those Cartesian anchors into a
translation-equivariant Dynamic Movement Primitive (DMP): it learns both hand
centroid paths relative to the cup and adds a newly observed cup center only
when a plan is sampled.

The output is a *reference path*, not a robot command.  It contains no IK,
collision checking, contact logic, DDS, or Unitree SDK integration.  Those
must remain explicit downstream gates before any hardware use.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


_EXPECTED_PHASES = (
    "approach",
    "contact",
    "bilateral_hold",
    "lift_start",
    "lower_start",
    "release",
)


def _finite_vector(value: Sequence[float], *, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


@dataclass(frozen=True)
class CartesianPlan:
    """Sampled bilateral hand-centroid reference in a body-fixed frame.

    Arrays are read-only and use SI units.  ``positions_m[:, 0]`` is the left
    rubber-hand centroid and ``positions_m[:, 1]`` is the right centroid.
    ``phase_index`` indexes ``phase_names``.
    """

    time_s: np.ndarray
    positions_m: np.ndarray
    velocities_mps: np.ndarray
    phase_index: np.ndarray
    phase_names: tuple[str, ...]
    cup_center_m: np.ndarray
    frame: str

    def __post_init__(self) -> None:
        count = self.time_s.shape[0]
        if self.time_s.shape != (count,):
            raise ValueError("time_s must be one-dimensional")
        if self.positions_m.shape != (count, 2, 3):
            raise ValueError("positions_m must have shape (samples, 2, 3)")
        if self.velocities_mps.shape != (count, 2, 3):
            raise ValueError("velocities_mps must have shape (samples, 2, 3)")
        if self.phase_index.shape != (count,):
            raise ValueError("phase_index must have shape (samples,)")
        if self.cup_center_m.shape != (3,):
            raise ValueError("cup_center_m must have shape (3,)")
        if count < 2 or np.any(np.diff(self.time_s) <= 0.0):
            raise ValueError("time_s must be strictly increasing")
        if not (
            np.isfinite(self.positions_m).all()
            and np.isfinite(self.velocities_mps).all()
            and np.isfinite(self.time_s).all()
        ):
            raise ValueError("plan arrays must be finite")
        if np.any(self.phase_index < 0) or np.any(
            self.phase_index >= len(self.phase_names)
        ):
            raise ValueError("phase_index is outside phase_names")
        for array in (
            self.time_s,
            self.positions_m,
            self.velocities_mps,
            self.phase_index,
            self.cup_center_m,
        ):
            array.setflags(write=False)

    @property
    def left_positions_m(self) -> np.ndarray:
        return self.positions_m[:, 0]

    @property
    def right_positions_m(self) -> np.ndarray:
        return self.positions_m[:, 1]

    def phase_labels(self) -> np.ndarray:
        """Return the phase label for every sample."""
        names = np.asarray(self.phase_names)
        return names[self.phase_index]


class DiscreteDMP:
    """Multi-dimensional discrete RBF DMP with an unscaled forcing term.

    The transformation system is

    ``tau**2 * y_ddot = alpha_z*(beta_z*(g-y)-tau*y_dot) + f(x)``

    where ``x`` is a decaying canonical phase.  The forcing function is fitted
    by ridge regression.  It is intentionally not amplitude-normalized: this
    avoids ill-conditioning for hand axes whose start and goal nearly match.
    """

    def __init__(
        self,
        *,
        n_dims: int,
        n_basis: int = 48,
        alpha_z: float = 25.0,
        beta_z: float | None = None,
        alpha_x: float = 5.0,
        ridge: float = 1.0e-8,
    ) -> None:
        if n_dims < 1:
            raise ValueError("n_dims must be positive")
        if n_basis < 4:
            raise ValueError("n_basis must be at least 4")
        if alpha_z <= 0.0 or alpha_x <= 0.0 or ridge < 0.0:
            raise ValueError("DMP gains must be positive and ridge non-negative")
        self.n_dims = int(n_dims)
        self.n_basis = int(n_basis)
        self.alpha_z = float(alpha_z)
        self.beta_z = float(alpha_z / 4.0 if beta_z is None else beta_z)
        self.alpha_x = float(alpha_x)
        self.ridge = float(ridge)
        if self.beta_z <= 0.0:
            raise ValueError("beta_z must be positive")

        # Evenly space basis centers in time, then map them to canonical phase.
        center_time = np.linspace(0.0, 1.0, self.n_basis)
        self.centers = np.exp(-self.alpha_x * center_time)
        delta = np.maximum(np.abs(np.diff(self.centers)), 1.0e-6)
        widths = 1.0 / np.square(delta)
        self.widths = np.empty(self.n_basis, dtype=np.float64)
        self.widths[:-1] = widths
        self.widths[-1] = widths[-1]

        self.duration_s: float | None = None
        self.start: np.ndarray | None = None
        self.goal: np.ndarray | None = None
        self.weights: np.ndarray | None = None

    @property
    def fitted(self) -> bool:
        return self.weights is not None

    def _features(self, canonical_x: np.ndarray) -> np.ndarray:
        phase = np.asarray(canonical_x, dtype=np.float64).reshape(-1)
        activations = np.exp(
            -self.widths[None, :] * np.square(phase[:, None] - self.centers[None, :])
        )
        normalizer = np.maximum(activations.sum(axis=1, keepdims=True), 1.0e-12)
        return activations / normalizer * phase[:, None]

    def fit(self, time_s: Sequence[float], positions: np.ndarray) -> "DiscreteDMP":
        """Fit the forcing term to a time-indexed demonstration."""
        time = np.asarray(time_s, dtype=np.float64)
        values = np.asarray(positions, dtype=np.float64)
        if time.ndim != 1 or time.size < 8:
            raise ValueError("time_s must contain at least eight samples")
        if values.shape != (time.size, self.n_dims):
            raise ValueError(
                f"positions must have shape ({time.size}, {self.n_dims})"
            )
        if not np.isfinite(time).all() or not np.isfinite(values).all():
            raise ValueError("demonstration must contain only finite values")
        delta = np.diff(time)
        if np.any(delta <= 0.0):
            raise ValueError("time_s must be strictly increasing")
        duration = float(time[-1] - time[0])
        normalized_time = (time - time[0]) / duration

        edge_order = 2 if time.size >= 3 else 1
        velocity = np.gradient(values, time, axis=0, edge_order=edge_order)
        acceleration = np.gradient(velocity, time, axis=0, edge_order=edge_order)
        start = values[0].copy()
        goal = values[-1].copy()
        forcing_target = (
            duration * duration * acceleration
            - self.alpha_z
            * (self.beta_z * (goal[None, :] - values) - duration * velocity)
        )
        canonical_x = np.exp(-self.alpha_x * normalized_time)
        features = self._features(canonical_x)
        lhs = features.T @ features + self.ridge * np.eye(self.n_basis)
        rhs = features.T @ forcing_target
        weights = np.linalg.solve(lhs, rhs)

        self.duration_s = duration
        self.start = start
        self.goal = goal
        self.weights = weights
        return self

    def rollout(
        self,
        *,
        samples: int,
        duration_s: float | None = None,
        start: Sequence[float] | None = None,
        goal: Sequence[float] | None = None,
        integration_substeps: int = 4,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate the fitted DMP and return time, position, and velocity."""
        if not self.fitted or self.start is None or self.goal is None:
            raise RuntimeError("DMP must be fitted before rollout")
        if samples < 2:
            raise ValueError("samples must be at least 2")
        if integration_substeps < 1:
            raise ValueError("integration_substeps must be positive")
        output_duration = self.duration_s if duration_s is None else float(duration_s)
        if output_duration is None or not np.isfinite(output_duration) or output_duration <= 0:
            raise ValueError("duration_s must be finite and positive")
        initial = self.start.copy() if start is None else _finite_vector(
            start, size=self.n_dims, name="start"
        )
        target = self.goal.copy() if goal is None else _finite_vector(
            goal, size=self.n_dims, name="goal"
        )

        output_time = np.linspace(0.0, output_duration, samples)
        position = np.empty((samples, self.n_dims), dtype=np.float64)
        velocity = np.empty_like(position)
        position[0] = initial
        velocity[0] = 0.0
        y = initial.copy()
        yd = np.zeros(self.n_dims, dtype=np.float64)
        elapsed = 0.0
        base_dt = output_duration / (samples - 1) / integration_substeps
        assert self.weights is not None
        for output_index in range(1, samples):
            for _ in range(integration_substeps):
                normalized_time = min(elapsed / output_duration, 1.0)
                canonical_x = np.exp(-self.alpha_x * normalized_time)
                forcing = self._features(np.array([canonical_x]))[0] @ self.weights
                acceleration = (
                    self.alpha_z
                    * (self.beta_z * (target - y) - output_duration * yd)
                    + forcing
                ) / (output_duration * output_duration)
                yd = yd + acceleration * base_dt
                y = y + yd * base_dt
                elapsed += base_dt
            position[output_index] = y
            velocity[output_index] = yd

        # The final anchor is an explicit controller contract.  Numerical DMP
        # convergence should not turn a known release waypoint into drift.
        position[0] = initial
        position[-1] = target
        if samples >= 3:
            velocity[0] = (position[1] - position[0]) / (
                output_time[1] - output_time[0]
            )
            velocity[-1] = (position[-1] - position[-2]) / (
                output_time[-1] - output_time[-2]
            )
        return output_time, position, velocity


class CupConditionedCartesianDMP:
    """Bilateral hand-centroid DMP represented relative to a cup center."""

    def __init__(
        self,
        *,
        dmp: DiscreteDMP,
        reference_cup_center_m: Sequence[float],
        phase_names: Sequence[str],
        phase_times_s: Sequence[float],
        source_waypoint_times_s: Sequence[float],
        source_waypoints_relative_m: np.ndarray,
        frame: str = "pelvis/base_stabilized",
        source_path: str | None = None,
    ) -> None:
        if dmp.n_dims != 6 or not dmp.fitted:
            raise ValueError("cup-conditioned Cartesian DMP must be a fitted 6-D DMP")
        self.dmp = dmp
        self.reference_cup_center_m = _finite_vector(
            reference_cup_center_m, size=3, name="reference_cup_center_m"
        )
        self.phase_names = tuple(str(name) for name in phase_names)
        self.phase_times_s = np.asarray(phase_times_s, dtype=np.float64)
        if len(self.phase_names) != self.phase_times_s.size:
            raise ValueError("phase_names and phase_times_s lengths differ")
        if tuple(self.phase_names) != _EXPECTED_PHASES:
            raise ValueError(f"unexpected phase order: {self.phase_names}")
        if self.phase_times_s[0] != 0.0 or np.any(np.diff(self.phase_times_s) <= 0.0):
            raise ValueError("phase times must start at zero and increase")
        self.source_waypoint_times_s = np.asarray(
            source_waypoint_times_s, dtype=np.float64
        )
        self.source_waypoints_relative_m = np.asarray(
            source_waypoints_relative_m, dtype=np.float64
        )
        expected = (self.source_waypoint_times_s.size, 2, 3)
        if self.source_waypoints_relative_m.shape != expected:
            raise ValueError(f"source waypoints must have shape {expected}")
        self.frame = str(frame)
        self.source_path = source_path

    @property
    def duration_s(self) -> float:
        assert self.dmp.duration_s is not None
        return self.dmp.duration_s

    @classmethod
    def from_expert_prior(
        cls,
        path: str | Path,
        *,
        n_basis: int = 56,
        fit_samples: int = 801,
    ) -> "CupConditionedCartesianDMP":
        """Load the existing retargeted expert prior and fit a bilateral DMP."""
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 3:
            raise ValueError("expert prior schema_version must be 3")
        reference_cup = _finite_vector(
            payload["cup_center_from_pelvis_m"], size=3, name="cup center"
        )
        timeline = payload["timeline"]
        phase_names = tuple(item["phase"] for item in timeline)
        phase_times = np.asarray([item["time_s"] for item in timeline], dtype=np.float64)
        if phase_names != _EXPECTED_PHASES:
            raise ValueError(f"unexpected expert phase order: {phase_names}")

        targets: Mapping[str, Mapping[str, Sequence[float]]] = payload[
            "desired_hand_centers_from_pelvis_m"
        ]
        points: list[tuple[float, np.ndarray]] = []

        def bilateral_at(phase: str) -> np.ndarray:
            return np.stack(
                (
                    _finite_vector(targets[phase]["left"], size=3, name=f"{phase}.left"),
                    _finite_vector(targets[phase]["right"], size=3, name=f"{phase}.right"),
                )
            )

        points.append((float(phase_times[0]), bilateral_at("approach")))
        clearance = payload.get("collision_avoidance_repair")
        if clearance:
            clear = bilateral_at("approach")
            clear[:, 2] = float(clearance["hand_center_z_from_pelvis_m"])
            points.append((float(clearance["time_s"]), clear))
        for phase, phase_time in zip(phase_names[1:-1], phase_times[1:-1], strict=True):
            points.append((float(phase_time), bilateral_at(phase)))

        placement = payload.get("placement_repair")
        if placement:
            anchor = payload["anchor"]
            lateral = float(anchor["lateral_offset_m"])
            vertical = float(placement["placement_vertical_offset_m"])
            place = np.stack(
                (
                    reference_cup + np.array((0.0, lateral, vertical)),
                    reference_cup + np.array((0.0, -lateral, vertical)),
                )
            )
            points.append((float(placement["place_time_s"]), place))
            points.append((float(placement["release_start_time_s"]), place.copy()))
        points.append((float(phase_times[-1]), bilateral_at("release")))
        points.sort(key=lambda item: item[0])
        waypoint_time = np.asarray([item[0] for item in points], dtype=np.float64)
        waypoint_abs = np.stack([item[1] for item in points])
        if np.any(np.diff(waypoint_time) <= 0.0):
            raise ValueError("expert Cartesian waypoint times must be unique and increasing")
        waypoint_relative = waypoint_abs - reference_cup[None, None, :]

        if fit_samples < max(64, waypoint_time.size * 4):
            raise ValueError("fit_samples is too small for the waypoint set")
        fit_time = np.linspace(waypoint_time[0], waypoint_time[-1], fit_samples)
        fit_relative = cls._minimum_jerk_interpolation(
            waypoint_time, waypoint_relative, fit_time
        )
        dmp = DiscreteDMP(n_dims=6, n_basis=n_basis)
        dmp.fit(fit_time, fit_relative.reshape(fit_samples, 6))
        return cls(
            dmp=dmp,
            reference_cup_center_m=reference_cup,
            phase_names=phase_names,
            phase_times_s=phase_times,
            source_waypoint_times_s=waypoint_time,
            source_waypoints_relative_m=waypoint_relative,
            source_path=str(source.resolve()),
        )

    @staticmethod
    def _minimum_jerk_interpolation(
        waypoint_time_s: np.ndarray,
        waypoint_values: np.ndarray,
        query_time_s: np.ndarray,
    ) -> np.ndarray:
        """Interpolate waypoints with zero velocity/acceleration at boundaries."""
        result = np.empty((query_time_s.size,) + waypoint_values.shape[1:], dtype=np.float64)
        segment = np.searchsorted(waypoint_time_s, query_time_s, side="right") - 1
        segment = np.clip(segment, 0, waypoint_time_s.size - 2)
        start_time = waypoint_time_s[segment]
        end_time = waypoint_time_s[segment + 1]
        fraction = np.clip((query_time_s - start_time) / (end_time - start_time), 0.0, 1.0)
        blend = 10.0 * fraction**3 - 15.0 * fraction**4 + 6.0 * fraction**5
        result[:] = waypoint_values[segment] + blend.reshape(
            (-1,) + (1,) * (waypoint_values.ndim - 1)
        ) * (waypoint_values[segment + 1] - waypoint_values[segment])
        result[query_time_s <= waypoint_time_s[0]] = waypoint_values[0]
        result[query_time_s >= waypoint_time_s[-1]] = waypoint_values[-1]
        return result

    def sample(
        self,
        cup_center_m: Sequence[float],
        *,
        samples: int = 401,
        duration_s: float | None = None,
    ) -> CartesianPlan:
        """Sample a bilateral path conditioned on a new cup center.

        Only translation conditioning is supported because the current camera
        pipeline supplies a 3-D lid/center point, not a reliable cup 6-D pose.
        """
        cup = _finite_vector(cup_center_m, size=3, name="cup_center_m")
        output_duration = self.duration_s if duration_s is None else float(duration_s)
        if not np.isfinite(output_duration) or output_duration <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        scale = output_duration / self.duration_s
        time, relative_flat, relative_velocity_flat = self.dmp.rollout(
            samples=samples,
            duration_s=output_duration,
        )
        positions = relative_flat.reshape(samples, 2, 3) + cup[None, None, :]
        velocities = relative_velocity_flat.reshape(samples, 2, 3)
        scaled_phase_times = self.phase_times_s * scale
        phase_index = np.searchsorted(scaled_phase_times, time, side="right") - 1
        phase_index = np.clip(phase_index, 0, len(self.phase_names) - 1).astype(np.int32)
        return CartesianPlan(
            time_s=time,
            positions_m=positions,
            velocities_mps=velocities,
            phase_index=phase_index,
            phase_names=self.phase_names,
            cup_center_m=cup.copy(),
            frame=self.frame,
        )

    def source_waypoints_for_cup(self, cup_center_m: Sequence[float]) -> np.ndarray:
        """Return the exact source anchors translated to a requested cup pose."""
        cup = _finite_vector(cup_center_m, size=3, name="cup_center_m")
        result = self.source_waypoints_relative_m + cup[None, None, :]
        result.setflags(write=False)
        return result
