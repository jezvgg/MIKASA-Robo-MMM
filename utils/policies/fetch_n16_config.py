"""Modality config for GR00T **N1.6** (HAMLET ``main`` branch) on the MIKASA Fetch corpus.

The N1.6 launcher takes a *file path*, not a registry name::

    --modality-config-path /path/to/fetch_n16_config.py

so nothing in ``third_party/hamlet`` has to be patched: importing this file
registers ``fetch_joint`` under ``EmbodimentTag.NEW_EMBODIMENT``.

Differences from the RoboMME preset (:file:`gr00t/configs/data/robomme_config.py`):

* three camera views instead of two (``image`` = left base, ``side_image`` = right base,
  ``wrist_image`` = hand);
* state 12-D in four groups (``single_arm`` 7, ``gripper`` 1, ``base_motion`` 3, ``torso`` 1);
* action 13-D in five groups (the same four plus the ``control_mode`` flag), still absolute
  joint targets (``pd_joint_pos``) — see ``research/hamlet_dataset_deviations.md``.

Resolution mixing is no longer a problem in N1.6: the pipeline resizes every view to
``DataConfig.image_target_size`` (224x224) centrally, so the 128x128 hand camera and the
256x256 base cameras can live in one batch without the per-group crop chain that N1.5 needed.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

VIDEO_KEYS = ["image", "wrist_image", "side_image"]
STATE_KEYS = ["single_arm", "gripper", "base_motion", "torso"]
ACTION_KEYS = ["single_arm", "gripper", "base_motion", "torso", "control_mode"]

#: 40-step absolute joint-target chunk (RoboMME preset value). The memory stride is *not*
#: derived from it in N1.6 — ``--memory-stride 16`` is passed separately by the launcher.
ACTION_HORIZON = 40

fetch_joint = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=VIDEO_KEYS),
    "state": ModalityConfig(delta_indices=[0], modality_keys=STATE_KEYS),
    "action": ModalityConfig(
        delta_indices=list(range(ACTION_HORIZON)),
        modality_keys=ACTION_KEYS,
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
            for _ in ACTION_KEYS
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.action.task_description"],
    ),
}

register_modality_config(fetch_joint, EmbodimentTag.NEW_EMBODIMENT)
