"""Kitchen scene 01: RoboCasa layout 0, style 0, fixture seed 101.

Fully deterministic: build config idx 0 and SEED 101 are pinned, so
every run rebuilds the same kitchen with the same fixture placements.
"""
from mani_skill.utils.registration import register_env

from scenes.Kitchen.base import RoboCasaFixedBuilder
from scenes.base import BaseSceneEnv


class KitchenScene01Builder(RoboCasaFixedBuilder):
    """Pinned to RoboCasa build config 0 (layout 0, style 0)."""

    BUILD_CONFIG_IDX = 0  # layout 0, style 0
    SEED = 101


@register_env("MikasaKitchen01-v0", max_episode_steps=200)
class KitchenScene01(BaseSceneEnv):
    BUILDER_CLS = KitchenScene01Builder
