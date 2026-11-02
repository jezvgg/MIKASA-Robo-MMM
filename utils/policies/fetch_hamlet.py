"""GR00T / HAMLET data configs for the ds_fetch 13-D ``pd_joint_pos`` corpus.

Usage from the HAMLET worktree (``third_party/hamlet``, branch ``n1.5``)::

    python scripts/gr00t_finetune.py \
        --data-config fetch_hamlet:FetchHamletDataConfig \
        --embodiment-tag new_embodiment --hamlet-mode finetune ...

GR00T resolves ``module:ClassName`` through
``gr00t.experiment.data_config.import_external_data_config``, which prepends the current
working directory to ``sys.path``. Copy or symlink this file into the training working
directory; nothing inside ``third_party/hamlet`` is patched.

Why the keys differ from ``single_panda_gripper``:

* **video** - the ds_fetch rig records three cameras, two base views at 256x256 and the hand
  view at 128x128, stored as ``observation.images.{left_base_camera_link,fetch_hand,
  right_base_camera_link}`` in LeRobot v3.0.
* **state/action** - the corpus was collected with ``control_mode="pd_joint_pos"`` and 13-D
  actions: arm joint targets 0-7, gripper 7-8, base 8-11, torso lift 11-12, control-mode
  flag 12-13 (see ``robots/fetch/actions.py``). Nothing is a quaternion or an end-effector
  pose, so no ``rotation_6d``/``axis_angle`` conversion is applied; every continuous slice
  is min/max normalised and the control-mode flag is binary.
* **language** - one instruction per task, looked up by ``task_index`` through
  ``meta/tasks.jsonl``. ``meta/modality.json`` must point
  ``annotation.human.task_description.original_key`` at ``task_index``; this matches the
  authors' own ``robomme_modality.json``.

Camera resolutions are not uniform (256x256 base, 128x128 hand), while
``VideoCrop.get_transform`` asserts a single resolution per transform
(``gr00t/data/transform/video.py:247-250``). The upstream configs never hit this because
RoboCasa renders every camera at one size. ``_video_transforms`` therefore applies the
crop/resize/jitter chain once per resolution group and then hands the concatenated keys to
``VideoToNumpy``/``ConcatTransform``, which are resolution agnostic. No re-encoding of the
corpus is needed.

The K-step video history (``[-(K-1)*S, ..., -S, 0]``) is rewritten at runtime by
``scripts/gr00t_finetune.py`` from ``--memory-window``. The stride ``S`` now comes from the
explicit ``--memory-stride`` flag (patched into the launcher, default falls back to the action
chunk length). We follow the RoboMME/HAMLET repo layout: **action chunk 40, memory stride 16**,
so K=4 covers 48 env steps (4.8 s at our 10 Hz) instead of the 12 s that a chunk-bound stride
of 40 would give. The defaults below (``action_indices = range(40)``,
``video_observation_indices = [-48, -32, -16, 0]``) match ``--memory-window 4 --memory-stride 16``.
"""

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)
from gr00t.experiment.data_config import SinglePandaGripperDataConfig

VIDEO_DELTAS = [-48, -32, -16, 0]

# Keys grouped by native resolution, because one VideoCrop cannot span two sizes.
BASE_VIEWS = ["video.image", "video.side_image"]  # 256x256 base cameras
HAND_VIEWS = ["video.wrist_image"]  # 128x128 hand camera
# The authors' RoboMME embodiment uses a front view plus a wrist view
# (``third_party/hamlet/gr00t/configs/data/robomme_config.py``).
PAPER_VIEWS = ["video.image", "video.wrist_image"]
ALL_VIEWS = BASE_VIEWS + HAND_VIEWS


def _video_transforms(video_keys: list[str]) -> list:
    """Crop/resize/jitter chain applied once per resolution group."""

    # Intersect -- never pass the whole group through, or a partial view set would ask the
    # dataset for a camera key that the config does not declare.
    groups = [
        [key for key in group if key in video_keys]
        for group in (BASE_VIEWS, HAND_VIEWS)
    ]
    transforms: list = []
    for group in groups:
        if not group:
            continue
        transforms.extend(
            [
                VideoToTensor(apply_to=group),
                VideoCrop(apply_to=group, scale=0.95),
                VideoResize(apply_to=group, height=224, width=224, interpolation="linear"),
                VideoColorJitter(
                    apply_to=group,
                    brightness=0.3,
                    contrast=0.4,
                    saturation=0.5,
                    hue=0.08,
                ),
            ]
        )
    transforms.append(VideoToNumpy(apply_to=video_keys))
    return transforms


class FetchDataConfigBase(SinglePandaGripperDataConfig):
    """ds_fetch keys, normalisation and action horizon shared by all variants."""

    video_keys = list(ALL_VIEWS)
    state_keys = ["state.single_arm", "state.gripper", "state.base_motion", "state.torso"]
    action_keys = [
        "action.single_arm",
        "action.gripper",
        "action.base_motion",
        "action.torso",
        "action.control_mode",
    ]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    # Action chunk 40, as in the HAMLET/RoboMME repo configs (``range(40)``). The launcher
    # rebuilds the action head when ``action_horizon`` differs from the checkpoint, copying
    # the compatible weights and re-initialising the horizon-sized future-token embeddings.
    action_indices = list(range(40))
    video_observation_indices = list(VIDEO_DELTAS)

    state_normalization_modes = {
        "state.single_arm": "min_max",
        "state.gripper": "min_max",
        "state.base_motion": "min_max",
        "state.torso": "min_max",
    }
    state_target_rotations: dict[str, str] = {}
    action_normalization_modes = {
        "action.single_arm": "min_max",
        "action.gripper": "min_max",
        "action.base_motion": "min_max",
        "action.torso": "min_max",
        "action.control_mode": "binary",
    }

    def modality_config(self) -> dict[str, ModalityConfig]:
        cfg = super().modality_config()
        cfg["video"] = ModalityConfig(
            delta_indices=self.video_observation_indices,
            modality_keys=self.video_keys,
        )
        return cfg

    def transform(self) -> ComposedModalityTransform:
        transforms = [
            *_video_transforms(self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=self.state_normalization_modes,
                target_rotations=self.state_target_rotations,
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=self.action_normalization_modes,
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            self._head_transform(),
        ]
        return ComposedModalityTransform(transforms=transforms)

    def _head_transform(self):
        """Final collator transform; overridden by each stage."""
        raise NotImplementedError


class FetchHamletDataConfig(FetchDataConfigBase):
    """K-step HAMLET finetune stage: memory window + moment tokens."""

    def _head_transform(self):
        from gr00t.model.transforms import HamletKStepTransform

        return HamletKStepTransform(
            state_horizon=len(self.observation_indices),
            action_horizon=len(self.action_indices),
            max_state_dim=64,
            max_action_dim=32,
        )


class FetchTclDataConfig(FetchDataConfigBase):
    """TCL pretraining stage: ``[0, -999]`` emits an (anchor, far-negative) pair."""

    video_observation_indices = [0, -999]

    def _head_transform(self):
        from gr00t.model.transforms import HamletTclTransform

        return HamletTclTransform(
            state_horizon=len(self.observation_indices),
            action_horizon=len(self.action_indices),
            max_state_dim=64,
            max_action_dim=32,
        )


class FetchVanillaDataConfig(FetchDataConfigBase):
    """``--hamlet-mode off`` control: single frame, plain GR00TTransform."""

    video_observation_indices = [0]

    def _head_transform(self):
        from gr00t.model.transforms import GR00TTransform

        return GR00TTransform(
            state_horizon=len(self.observation_indices),
            action_horizon=len(self.action_indices),
            max_state_dim=64,
            max_action_dim=32,
        )


# Front + wrist only: the authors' view set for memory benchmarks. Fewer video tokens
# (8 instead of 12 per history window) and cheaper vision encoding.
class FetchHamletDataConfigPaperViews(FetchHamletDataConfig):
    video_keys = list(PAPER_VIEWS)


class FetchTclDataConfigPaperViews(FetchTclDataConfig):
    video_keys = list(PAPER_VIEWS)


class FetchVanillaDataConfigPaperViews(FetchVanillaDataConfig):
    video_keys = list(PAPER_VIEWS)
