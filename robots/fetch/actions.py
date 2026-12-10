"""Fetch action contract shared by planners and task-level helpers."""

import numpy as np

#: The 13 control channels, in controller order: the seven arm joints, the gripper,
#: the two head joints, the torso lift and the two base commands. `pd_joint_pos`
#: sends absolute targets; the delta modes send the step, same order.
ACTION_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "upperarm_roll_joint",
    "elbow_flex_joint",
    "forearm_roll_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
    "gripper",
    "head_pan_joint",
    "head_tilt_joint",
    "torso_lift_joint",
    "base_forward_velocity",
    "base_yaw_velocity",
)
ARM_JOINTS = ACTION_NAMES[:7]
#: The three joints that change the tool's roll (the ones IK must keep upright).
ARM_ROLL_JOINTS = (ARM_JOINTS[2], ARM_JOINTS[4], ARM_JOINTS[6])
BODY_JOINTS = ("torso_lift_joint", "head_pan_joint", "head_tilt_joint")


def base_cmd(forward: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    """Return the nonholonomic Fetch base command ``[forward, yaw]``."""
    return np.array([forward, yaw])
