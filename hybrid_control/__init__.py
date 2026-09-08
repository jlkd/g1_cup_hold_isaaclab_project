"""CPU-only hybrid-control building blocks for the G1 cup task.

This package deliberately has no Isaac Lab, robot SDK, DDS, or command
publisher imports.  It is safe to import in dataset tooling and unit tests.
"""

from .cup_conditioned_dmp import (
    CartesianPlan,
    CupConditionedCartesianDMP,
    DiscreteDMP,
)
from .joint_target_plan import AbsoluteJointTargetPlan
from .scene_spec import (
    SCENE_FRAME,
    SCENE_SCHEMA_VERSION,
    SceneSpec,
    SceneValidation,
    nominal_training_scene,
)
from .dual_arm_ik import (
    DualArmIKPlanner,
    IKReachabilityReport,
    IKUnreachableError,
    JointTrajectoryPlan,
)

__all__ = [
    "CartesianPlan",
    "CupConditionedCartesianDMP",
    "AbsoluteJointTargetPlan",
    "DiscreteDMP",
    "DualArmIKPlanner",
    "IKReachabilityReport",
    "IKUnreachableError",
    "JointTrajectoryPlan",
    "SCENE_FRAME",
    "SCENE_SCHEMA_VERSION",
    "SceneSpec",
    "SceneValidation",
    "nominal_training_scene",
]
