"""Kitchen scene 04: RoboCasa layout 7, style 7, fixture seed 104.

Fully deterministic: build config idx 91 and SEED 104 are pinned, so
every run rebuilds the same kitchen with the same fixture placements.
"""
from mani_skill.utils.registration import register_env

from scenes.Apartment.base import RoboTHORTopdownCamera
from scenes.Kitchen.base import RoboCasaFixedBuilder
from scenes.base import BaseSceneEnv


class KitchenScene04Builder(RoboCasaFixedBuilder):
    """Pinned to RoboCasa build config 91 (layout 7, style 7)."""

    BUILD_CONFIG_IDX = 91  # layout 7, style 7
    SEED = 104


@register_env("MikasaKitchen04-v0", max_episode_steps=200)
class KitchenScene04(RoboTHORTopdownCamera, BaseSceneEnv):
    BUILDER_CLS = KitchenScene04Builder
