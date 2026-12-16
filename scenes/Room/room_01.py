"""Room scene 01: ReplicaCAD apt_0, seed 201.

Fully deterministic: build config idx 0 and SEED 201 are pinned, so
every run rebuilds the same room with the same object placements.
"""
from mani_skill.utils.registration import register_env

from scenes.Room.base import ReplicaCADFixedBuilder
from scenes.base import BaseSceneEnv


class RoomScene01Builder(ReplicaCADFixedBuilder):
    """Pinned to ReplicaCAD scene config 0 (apt_0)."""

    BUILD_CONFIG_IDX = 0
    SEED = 201


@register_env("MikasaRoom01-v0", max_episode_steps=200)
class RoomScene01(BaseSceneEnv):
    BUILDER_CLS = RoomScene01Builder
