"""Shared base for the ReplicaCAD room scenes in `scenes/Room/`."""

from mani_skill.utils.scene_builder.replicacad.scene_builder import (
    ReplicaCADSceneBuilder,
)

from scenes.base import FixedSeedSceneBuilder


class ReplicaCADFixedBuilder(FixedSeedSceneBuilder, ReplicaCADSceneBuilder):
    """ReplicaCAD apartment/room pinned to one scene config and one seed.

    ``BUILD_CONFIG_IDX`` indexes the dataset's ``scene_configs.json`` scene
    list (apt_0 .. apt_5). The engine builder supplies its own lighting and
    teleports the robot to its safe spawn ([-1, 0, 0.02]) in initialize().
    """
