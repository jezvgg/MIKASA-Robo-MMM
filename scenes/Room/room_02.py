"""Room scene 02: ReplicaCAD apt_1, seed 202.

Fully deterministic: build config idx 1 and SEED 202 are pinned, so
every run rebuilds the same room with the same object placements.
"""
from mani_skill.utils.registration import register_env

from scenes.Room.base import ReplicaCADFixedBuilder
from scenes.base import BaseSceneEnv


class RoomScene02Builder(ReplicaCADFixedBuilder):
    """Pinned to ReplicaCAD scene config 1 (apt_1)."""

    BUILD_CONFIG_IDX = 1
    SEED = 202


@register_env("MikasaRoom02-v0", max_episode_steps=200)
class RoomScene02(BaseSceneEnv):
    BUILDER_CLS = RoomScene02Builder
