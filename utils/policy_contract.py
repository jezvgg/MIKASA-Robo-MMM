"""Robot/policy boundary constants shared by recording, training and serving.

Kept free of simulation imports: the OpenPI and MemER training environments install
the repository without the simulator stack, yet they still have to describe the same
contract a policy server advertises. `utils.collection.contract` re-exports everything
here, so recording code has one import site.
"""

from __future__ import annotations

DATASET_REPO_ID = "MIKASA-Robo-MMM/MIKASA-Robo-MMM"
ROBOT = "ds_fetch"
CONTROL_MODE = "pd_joint_pos"
CONTROL_FPS = 20
POLICY_FPS = 10
ACTION_REPEAT = CONTROL_FPS // POLICY_FPS
STATE_DIM = 12
ACTION_DIM = 13
# Recording order, which is also the order a policy server advertises.
CAMERAS = {
    "left_base_camera_link": (256, 256, 3),
    "right_base_camera_link": (256, 256, 3),
    "fetch_hand": (128, 128, 3),
}
# Which canonical camera fills which policy-observation slot. Every adapter reads this
# instead of indexing `CAMERAS`, whose recording order does not match the slot names.
OBSERVATION_CAMERAS = {
    "observation/image": "left_base_camera_link",
    "observation/hand_image": "fetch_hand",
    "observation/side_image": "right_base_camera_link",
}


def policy_metadata() -> dict:
    """The contract every policy server advertises; collection clients enforce it."""
    return {
        "robot": ROBOT,
        "control_mode": CONTROL_MODE,
        "control_fps": CONTROL_FPS,
        "policy_fps": POLICY_FPS,
        "action_repeat": ACTION_REPEAT,
        "action_dim": ACTION_DIM,
        "state_dim": STATE_DIM,
        "cameras": {name: list(shape) for name, shape in CAMERAS.items()},
    }
