"""Room scene 03: ReplicaCAD apt_2, seed 203.

Fully deterministic: build config idx 2 and SEED 203 are pinned, so
every run rebuilds the same room with the same object placements.
"""
from mani_skill.utils.registration import register_env

from scenes.Room.base import ReplicaCADFixedBuilder
from scenes.base import BaseSceneEnv


class RoomScene03Builder(ReplicaCADFixedBuilder):
    """Pinned to ReplicaCAD scene config 2 (apt_2)."""

    BUILD_CONFIG_IDX = 2
    SEED = 203


@register_env("MikasaRoom03-v0", max_episode_steps=200)
class RoomScene03(BaseSceneEnv):
    BUILDER_CLS = RoomScene03Builder
