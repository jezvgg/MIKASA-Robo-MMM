"""Kitchen scene 03: RoboCasa layout 4, style 2, fixture seed 103.

Fully deterministic: build config idx 50 and SEED 103 are pinned, so
every run rebuilds the same kitchen with the same fixture placements.
"""
from mani_skill.utils.registration import register_env

from scenes.Kitchen.base import RoboCasaFixedBuilder
from scenes.base import BaseSceneEnv


class KitchenScene03Builder(RoboCasaFixedBuilder):
    """Pinned to RoboCasa build config 50 (layout 4, style 2)."""

    BUILD_CONFIG_IDX = 50  # layout 4, style 2
    SEED = 103


@register_env("MikasaKitchen03-v0", max_episode_steps=200)
class KitchenScene03(BaseSceneEnv):
    BUILDER_CLS = KitchenScene03Builder
