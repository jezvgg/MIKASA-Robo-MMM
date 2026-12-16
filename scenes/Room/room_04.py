"""Room scene 04: ReplicaCAD apt_3, seed 204.

Fully deterministic: build config idx 3 and SEED 204 are pinned, so
every run rebuilds the same room with the same object placements.
"""
from mani_skill.utils.registration import register_env

from scenes.Room.base import ReplicaCADFixedBuilder
from scenes.base import BaseSceneEnv


class RoomScene04Builder(ReplicaCADFixedBuilder):
    """Pinned to ReplicaCAD scene config 3 (apt_3)."""

    BUILD_CONFIG_IDX = 3
    SEED = 204


@register_env("MikasaRoom04-v0", max_episode_steps=200)
class RoomScene04(BaseSceneEnv):
    BUILDER_CLS = RoomScene04Builder
