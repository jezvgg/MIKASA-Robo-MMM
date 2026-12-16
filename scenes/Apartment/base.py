"""Shared base for the AI2THOR apartment scenes in `scenes/Apartment/`."""

from mani_skill.utils.scene_builder.ai2thor.variants import RoboTHORSceneBuilder

from scenes.base import FixedSeedSceneBuilder


class RoboTHORFixedBuilder(FixedSeedSceneBuilder, RoboTHORSceneBuilder):
    """AI2THOR RoboTHOR apartment pinned to one scene config and one seed.

    ``BUILD_CONFIG_IDX`` indexes the RoboTHOR config list (75 scenes). The
    engine's initialize() only knows start poses for config idx 0-6
    (FETCH_BUILD_CONFIG_IDX_TO_START_POS), so apartment scenes must pin an
    idx in that range.
    """
