"""Offline fixed-waist dual-arm inverse kinematics for Cartesian DMP plans.

This module is deliberately planner-only.  It has no Isaac Lab, DDS, Unitree
SDK, actuator, or command-publisher imports.  A plan is rejected by default if
either hand misses the requested Cartesian path by more than the configured
threshold.  Callers must opt in explicitly to inspect an unreachable partial
solution.

Pinocchio and SciPy are loaded only when a planner is constructed, allowing
the rest of :mod:`hybrid_control` to remain importable in lightweight CPU
environments that do not contain the kinematics dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .cup_conditioned_dmp import CartesianPlan, _finite_vector


ARM_JOINTS = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
HAND_CENTROID_M = {
    "left": np.array((0.066605, -0.006609, 0.003178), dtype=np.float64),
    "right": np.array((0.066605, 0.006609, 0.003178), dtype=np.float64),
}


def _load_kinematics_dependencies() -> tuple[Any, Any]:
    try:
        pin = importlib.import_module("pinocchio")
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "DualArmIKPlanner requires Pinocchio. Use the Isaac Lab Python "
            "environment or install Pinocchio in an isolated CPU environment."
        ) from error
    try:
        optimize = importlib.import_module("scipy.optimize")
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "DualArmIKPlanner requires scipy.optimize.least_squares"
        ) from error
    return pin, optimize.least_squares


@dataclass(frozen=True)
class IKReachabilityReport:
    """Machine-readable acceptance result for one IK trajectory."""

    reachable: bool
    position_abort_threshold_m: float
    orientation_abort_threshold_rad: float | None
    max_position_error_m: float
    rms_position_error_m: float
    max_orientation_error_rad: float
    side_max_position_error_m: tuple[float, float]
    unreachable_sample_indices: tuple[int, ...]
    worst_sample_index: int
    worst_time_s: float
    worst_phase: str
    worst_side: str
    joint_limit_clip_count: int
    minimum_joint_limit_margin_rad: float
    maximum_joint_step_rad: float
    optimizer_failure_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "reachable": self.reachable,
            "position_abort_threshold_m": self.position_abort_threshold_m,
            "orientation_abort_threshold_rad": self.orientation_abort_threshold_rad,
            "max_position_error_m": self.max_position_error_m,
            "rms_position_error_m": self.rms_position_error_m,
            "max_orientation_error_rad": self.max_orientation_error_rad,
            "side_max_position_error_m": {
                "left": self.side_max_position_error_m[0],
                "right": self.side_max_position_error_m[1],
            },
            "unreachable_sample_indices": list(self.unreachable_sample_indices),
            "worst_sample_index": self.worst_sample_index,
            "worst_time_s": self.worst_time_s,
            "worst_phase": self.worst_phase,
            "worst_side": self.worst_side,
            "joint_limit_clip_count": self.joint_limit_clip_count,
            "minimum_joint_limit_margin_rad": self.minimum_joint_limit_margin_rad,
            "maximum_joint_step_rad": self.maximum_joint_step_rad,
            "optimizer_failure_count": self.optimizer_failure_count,
        }

    def summary(self) -> str:
        disposition = "reachable" if self.reachable else "UNREACHABLE"
        return (
            f"{disposition}: max hand error {self.max_position_error_m:.4f} m "
            f"(threshold {self.position_abort_threshold_m:.4f} m); worst at "
            f"sample {self.worst_sample_index}, t={self.worst_time_s:.3f} s, "
            f"phase={self.worst_phase}, side={self.worst_side}"
        )


class IKUnreachableError(RuntimeError):
    """Raised when a Cartesian plan fails the configured reachability gate."""

    def __init__(self, report: IKReachabilityReport) -> None:
        self.report = report
        super().__init__(
            report.summary()
            + "; no executable joint plan was returned. Move the robot/cup or "
            "change the high-level stance before planning again."
        )


@dataclass(frozen=True)
class JointTrajectoryPlan:
    """Offline 14-arm joint reference with its Cartesian verification data."""

    time_s: np.ndarray
    joint_positions_rad: np.ndarray
    joint_names: tuple[str, ...]
    achieved_positions_m: np.ndarray
    position_errors_m: np.ndarray
    orientation_errors_rad: np.ndarray
    sample_reachable: np.ndarray
    phase_index: np.ndarray
    phase_names: tuple[str, ...]
    report: IKReachabilityReport
    source_frame: str
    urdf_path: str

    def __post_init__(self) -> None:
        count = self.time_s.size
        expected_joints = (count, len(self.joint_names))
        if self.time_s.shape != (count,) or np.any(np.diff(self.time_s) <= 0.0):
            raise ValueError("joint plan time_s must be strictly increasing")
        if self.joint_positions_rad.shape != expected_joints:
            raise ValueError(f"joint_positions_rad must have shape {expected_joints}")
        if self.achieved_positions_m.shape != (count, 2, 3):
            raise ValueError("achieved_positions_m must have shape (samples, 2, 3)")
        if self.position_errors_m.shape != (count, 2):
            raise ValueError("position_errors_m must have shape (samples, 2)")
        if self.orientation_errors_rad.shape != (count, 2):
            raise ValueError("orientation_errors_rad must have shape (samples, 2)")
        if self.sample_reachable.shape != (count,):
            raise ValueError("sample_reachable must have shape (samples,)")
        if self.phase_index.shape != (count,):
            raise ValueError("phase_index must have shape (samples,)")
        if not all(
            np.isfinite(array).all()
            for array in (
                self.time_s,
                self.joint_positions_rad,
                self.achieved_positions_m,
                self.position_errors_m,
                self.orientation_errors_rad,
            )
        ):
            raise ValueError("joint plan arrays must be finite")
        for array in (
            self.time_s,
            self.joint_positions_rad,
            self.achieved_positions_m,
            self.position_errors_m,
            self.orientation_errors_rad,
            self.sample_reachable,
            self.phase_index,
        ):
            array.setflags(write=False)

    @property
    def joint_targets_rad(self) -> np.ndarray:
        """Alias used by the Isaac evaluation adapter."""
        return self.joint_positions_rad

    def save_npz(
        self,
        path: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write the evaluator's versioned absolute-joint-plan interchange."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "source_frame": self.source_frame,
            "urdf_path": self.urdf_path,
            "reachability": self.report.to_dict(),
        }
        if metadata:
            payload["user_metadata"] = dict(metadata)
        np.savez_compressed(
            output,
            schema_version=np.asarray("g1-absolute-arm-joint-plan-v1"),
            time_s=self.time_s,
            joint_targets_rad=self.joint_positions_rad,
            joint_names=np.asarray(self.joint_names),
            position_errors_m=self.position_errors_m,
            reachable=self.sample_reachable,
            metadata_json=np.asarray(json.dumps(payload, sort_keys=True)),
        )
        return output.resolve()


class DualArmIKPlanner:
    """Sequential fixed-waist IK with posture and orientation preservation."""

    def __init__(
        self,
        *,
        pin: Any,
        least_squares: Any,
        model: Any,
        urdf_path: Path,
        expert_prior: Mapping[str, Any] | None,
        expert_prior_path: Path | None,
        joint_limit_margin_rad: float = 1.0e-6,
        position_weight: float = 35.0,
        orientation_weight: float = 0.12,
        continuity_weight: float = 0.02,
        reference_weight: float = 0.004,
    ) -> None:
        if joint_limit_margin_rad < 0.0:
            raise ValueError("joint_limit_margin_rad must be non-negative")
        if min(position_weight, orientation_weight, continuity_weight) <= 0.0:
            raise ValueError("IK weights must be positive")
        if reference_weight < 0.0:
            raise ValueError("reference_weight must be non-negative")
        self.pin = pin
        self._least_squares = least_squares
        self.model = model
        self.urdf_path = urdf_path.resolve()
        self.expert_prior_path = (
            expert_prior_path.resolve() if expert_prior_path is not None else None
        )
        self.joint_names = ARM_JOINTS
        if expert_prior is not None:
            prior_names = tuple(expert_prior["controlled_joint_order"])
            if prior_names != self.joint_names:
                raise ValueError("expert prior does not use the required 14-arm joint order")
        self._joint_q_ids = np.asarray(
            [self._joint_q_index(name) for name in self.joint_names], dtype=np.int64
        )
        self._joint_lower = (
            np.asarray(model.lowerPositionLimit[self._joint_q_ids], dtype=np.float64)
            + joint_limit_margin_rad
        )
        self._joint_upper = (
            np.asarray(model.upperPositionLimit[self._joint_q_ids], dtype=np.float64)
            - joint_limit_margin_rad
        )
        if np.any(self._joint_lower >= self._joint_upper):
            raise ValueError("invalid arm joint limits after applying margin")
        self._q_base = pin.neutral(model)
        for side in ("left", "right"):
            for suffix, value in (
                ("hip_pitch_joint", -0.10),
                ("knee_joint", 0.30),
                ("ankle_pitch_joint", -0.20),
            ):
                self._q_base[self._joint_q_index(f"{side}_{suffix}")] = value
        for name in WAIST_JOINTS:
            self._q_base[self._joint_q_index(name)] = 0.0
        self._frames = tuple(
            self._frame_id(f"{side}_rubber_hand") for side in ("left", "right")
        )
        self._centroid_offsets = (
            HAND_CENTROID_M["left"],
            HAND_CENTROID_M["right"],
        )
        self._data = model.createData()
        self.position_weight = float(position_weight)
        self.orientation_weight = float(orientation_weight)
        self.continuity_weight = float(continuity_weight)
        self.reference_weight = float(reference_weight)
        self._reference_time_s: np.ndarray | None = None
        self._reference_q: np.ndarray | None = None
        if expert_prior is not None:
            trajectory = expert_prior.get("trajectory")
            if not trajectory:
                raise ValueError("expert prior must contain a dense trajectory")
            self._reference_time_s = np.asarray(trajectory["time_s"], dtype=np.float64)
            self._reference_q = np.asarray(trajectory["q_arm14_rad"], dtype=np.float64)
            if self._reference_q.shape != (self._reference_time_s.size, 14):
                raise ValueError("expert trajectory must have shape (samples, 14)")
            if np.any(np.diff(self._reference_time_s) <= 0.0):
                raise ValueError("expert trajectory times must be strictly increasing")

    @classmethod
    def from_urdf(
        cls,
        urdf_path: str | Path,
        *,
        expert_prior_path: str | Path | None = None,
        **kwargs: Any,
    ) -> "DualArmIKPlanner":
        pin, least_squares = _load_kinematics_dependencies()
        urdf = Path(urdf_path)
        model = pin.buildModelFromUrdf(str(urdf))
        prior_path = Path(expert_prior_path) if expert_prior_path is not None else None
        prior = (
            json.loads(prior_path.read_text(encoding="utf-8"))
            if prior_path is not None
            else None
        )
        return cls(
            pin=pin,
            least_squares=least_squares,
            model=model,
            urdf_path=urdf,
            expert_prior=prior,
            expert_prior_path=prior_path,
            **kwargs,
        )

    def _joint_q_index(self, name: str) -> int:
        joint_id = self.model.getJointId(name)
        if joint_id == 0:
            raise ValueError(f"URDF is missing joint {name!r}")
        joint = self.model.joints[joint_id]
        if joint.nq != 1:
            raise ValueError(f"joint {name!r} is not a scalar joint")
        return int(joint.idx_q)

    def _frame_id(self, name: str) -> int:
        frame_id = int(self.model.getFrameId(name))
        if frame_id >= self.model.nframes:
            raise ValueError(f"URDF is missing frame {name!r}")
        return frame_id

    def joint_limits_rad(self) -> tuple[np.ndarray, np.ndarray]:
        lower = self._joint_lower.copy()
        upper = self._joint_upper.copy()
        lower.setflags(write=False)
        upper.setflags(write=False)
        return lower, upper

    def reference_joint_positions(self, plan: CartesianPlan) -> np.ndarray:
        """Interpolate the dense expert posture prior onto a Cartesian plan."""
        if self._reference_time_s is None or self._reference_q is None:
            raise ValueError(
                "no expert prior was loaded; provide reference_joint_positions_rad"
            )
        normalized = plan.time_s / plan.time_s[-1]
        reference_query = normalized * self._reference_time_s[-1]
        result = np.stack(
            [
                np.interp(reference_query, self._reference_time_s, self._reference_q[:, joint])
                for joint in range(14)
            ],
            axis=1,
        )
        return np.clip(result, self._joint_lower, self._joint_upper)

    def _configuration(self, q_arm: np.ndarray) -> np.ndarray:
        q = self._q_base.copy()
        q[self._joint_q_ids] = q_arm
        return q

    def _hand_poses(
        self, q_arm: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        self.pin.forwardKinematics(self.model, self._data, self._configuration(q_arm))
        self.pin.updateFramePlacements(self.model, self._data)
        positions = np.empty((2, 3), dtype=np.float64)
        rotations: list[np.ndarray] = []
        for side_index, (frame, offset) in enumerate(
            zip(self._frames, self._centroid_offsets, strict=True)
        ):
            pose = self._data.oMf[frame]
            positions[side_index] = pose.translation + pose.rotation @ offset
            rotations.append(pose.rotation.copy())
        return positions, (rotations[0], rotations[1])

    def plan(
        self,
        cartesian_plan: CartesianPlan,
        *,
        reference_joint_positions_rad: np.ndarray | None = None,
        initial_joint_positions_rad: Sequence[float] | None = None,
        position_abort_threshold_m: float = 0.010,
        orientation_abort_threshold_rad: float | None = 0.35,
        maximum_joint_step_rad: float | None = None,
        max_solver_evaluations: int = 120,
        abort_on_unreachable: bool = True,
    ) -> JointTrajectoryPlan:
        """Solve and verify a sequential fixed-waist 14-joint trajectory.

        ``abort_on_unreachable=True`` is the safety default.  Setting it to
        false is intended only for offline diagnosis; the returned report and
        per-sample ``sample_reachable`` flags remain false.
        """
        if cartesian_plan.frame not in ("pelvis/base_stabilized", "pelvis/base_link"):
            raise ValueError(
                "Cartesian plan must be expressed from the pelvis/base frame"
            )
        if position_abort_threshold_m <= 0.0:
            raise ValueError("position_abort_threshold_m must be positive")
        if orientation_abort_threshold_rad is not None and orientation_abort_threshold_rad <= 0:
            raise ValueError("orientation_abort_threshold_rad must be positive or None")
        if maximum_joint_step_rad is not None and maximum_joint_step_rad <= 0:
            raise ValueError("maximum_joint_step_rad must be positive or None")
        if max_solver_evaluations < 10:
            raise ValueError("max_solver_evaluations must be at least 10")
        count = cartesian_plan.time_s.size
        if reference_joint_positions_rad is None:
            reference = self.reference_joint_positions(cartesian_plan)
        else:
            reference = np.asarray(reference_joint_positions_rad, dtype=np.float64)
            if reference.shape != (count, 14):
                raise ValueError(
                    f"reference_joint_positions_rad must have shape ({count}, 14)"
                )
            if not np.isfinite(reference).all():
                raise ValueError("reference joint positions must be finite")
            reference = np.clip(reference, self._joint_lower, self._joint_upper)
        initial = (
            reference[0].copy()
            if initial_joint_positions_rad is None
            else _finite_vector(
                initial_joint_positions_rad,
                size=14,
                name="initial_joint_positions_rad",
            )
        )
        previous = np.clip(initial, self._joint_lower, self._joint_upper)

        desired_rotations: list[tuple[np.ndarray, np.ndarray]] = []
        for reference_row in reference:
            _, rotations = self._hand_poses(reference_row)
            desired_rotations.append(rotations)

        solutions = np.empty((count, 14), dtype=np.float64)
        achieved = np.empty((count, 2, 3), dtype=np.float64)
        position_errors = np.empty((count, 2), dtype=np.float64)
        orientation_errors = np.empty((count, 2), dtype=np.float64)
        clip_count = 0
        optimizer_failures = 0

        for sample_index in range(count):
            target_positions = cartesian_plan.positions_m[sample_index]
            target_rotations = desired_rotations[sample_index]
            reference_row = reference[sample_index]
            lower = self._joint_lower
            upper = self._joint_upper
            if maximum_joint_step_rad is not None and sample_index > 0:
                lower = np.maximum(lower, previous - maximum_joint_step_rad)
                upper = np.minimum(upper, previous + maximum_joint_step_rad)
            seed = np.clip(previous, lower, upper)

            def residual(q_arm: np.ndarray) -> np.ndarray:
                hand_positions, hand_rotations = self._hand_poses(q_arm)
                values: list[float] = []
                for side_index in range(2):
                    values.extend(
                        self.position_weight
                        * (hand_positions[side_index] - target_positions[side_index])
                    )
                    rotation_error = self.pin.log3(
                        target_rotations[side_index].T @ hand_rotations[side_index]
                    )
                    values.extend(self.orientation_weight * rotation_error)
                values.extend(self.continuity_weight * (q_arm - previous))
                values.extend(self.reference_weight * (q_arm - reference_row))
                return np.asarray(values, dtype=np.float64)

            result = self._least_squares(
                residual,
                seed,
                bounds=(lower, upper),
                max_nfev=max_solver_evaluations,
                ftol=1.0e-8,
                xtol=1.0e-8,
                gtol=1.0e-8,
            )
            if not result.success:
                optimizer_failures += 1
            clipped = np.clip(result.x, self._joint_lower, self._joint_upper)
            clip_count += int(np.count_nonzero(np.abs(clipped - result.x) > 1.0e-12))
            solutions[sample_index] = clipped
            hand_positions, hand_rotations = self._hand_poses(clipped)
            achieved[sample_index] = hand_positions
            position_errors[sample_index] = np.linalg.norm(
                hand_positions - target_positions, axis=1
            )
            for side_index in range(2):
                orientation_errors[sample_index, side_index] = np.linalg.norm(
                    self.pin.log3(
                        target_rotations[side_index].T @ hand_rotations[side_index]
                    )
                )
            previous = clipped

        sample_reachable = np.max(position_errors, axis=1) <= position_abort_threshold_m
        if orientation_abort_threshold_rad is not None:
            sample_reachable &= (
                np.max(orientation_errors, axis=1) <= orientation_abort_threshold_rad
            )
        # ``least_squares`` can exhaust its evaluation budget after already
        # reaching a geometrically acceptable iterate.  Preserve that count
        # in the report, but let the explicit position/orientation thresholds
        # decide reachability instead of rejecting a verified solution solely
        # because of optimizer status.
        error_flat_index = int(np.argmax(position_errors))
        worst_sample, worst_side_index = np.unravel_index(
            error_flat_index, position_errors.shape
        )
        lower_margin = solutions - self._joint_lower[None, :]
        upper_margin = self._joint_upper[None, :] - solutions
        joint_steps = np.abs(np.diff(solutions, axis=0))
        max_step = float(joint_steps.max()) if joint_steps.size else 0.0
        unreachable_indices = tuple(
            int(index) for index in np.flatnonzero(~sample_reachable)
        )
        report = IKReachabilityReport(
            reachable=not unreachable_indices,
            position_abort_threshold_m=float(position_abort_threshold_m),
            orientation_abort_threshold_rad=(
                None
                if orientation_abort_threshold_rad is None
                else float(orientation_abort_threshold_rad)
            ),
            max_position_error_m=float(position_errors.max()),
            rms_position_error_m=float(np.sqrt(np.mean(position_errors**2))),
            max_orientation_error_rad=float(orientation_errors.max()),
            side_max_position_error_m=(
                float(position_errors[:, 0].max()),
                float(position_errors[:, 1].max()),
            ),
            unreachable_sample_indices=unreachable_indices,
            worst_sample_index=int(worst_sample),
            worst_time_s=float(cartesian_plan.time_s[worst_sample]),
            worst_phase=cartesian_plan.phase_names[
                int(cartesian_plan.phase_index[worst_sample])
            ],
            worst_side=("left", "right")[int(worst_side_index)],
            joint_limit_clip_count=clip_count,
            minimum_joint_limit_margin_rad=float(
                min(lower_margin.min(), upper_margin.min())
            ),
            maximum_joint_step_rad=max_step,
            optimizer_failure_count=optimizer_failures,
        )
        result_plan = JointTrajectoryPlan(
            time_s=cartesian_plan.time_s.copy(),
            joint_positions_rad=solutions,
            joint_names=self.joint_names,
            achieved_positions_m=achieved,
            position_errors_m=position_errors,
            orientation_errors_rad=orientation_errors,
            sample_reachable=sample_reachable.astype(bool),
            phase_index=cartesian_plan.phase_index.copy(),
            phase_names=cartesian_plan.phase_names,
            report=report,
            source_frame=cartesian_plan.frame,
            urdf_path=str(self.urdf_path),
        )
        if not report.reachable and abort_on_unreachable:
            raise IKUnreachableError(report)
        return result_plan
