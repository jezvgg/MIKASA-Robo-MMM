"""Kitchen scene 02: RoboCasa layout 1, style 1, fixture seed 102.

Fully deterministic: build config idx 13 and SEED 102 are pinned, so
every run rebuilds the same kitchen with the same fixture placements.
"""
from mani_skill.utils.registration import register_env

from scenes.Kitchen.base import RoboCasaFixedBuilder
from scenes.base import BaseSceneEnv


class KitchenScene02Builder(RoboCasaFixedBuilder):
    """Pinned to RoboCasa build config 13 (layout 1, style 1)."""

    BUILD_CONFIG_IDX = 13  # layout 1, style 1
    SEED = 102


@register_env("MikasaKitchen02-v0", max_episode_steps=200)
class KitchenScene02(BaseSceneEnv):
    BUILDER_CLS = KitchenScene02Builder
