"""Apartment scene 03: AI2THOR RoboTHOR config 4, seed 303.

Fully deterministic: build config idx 4 and SEED 303 are pinned, so
every run rebuilds the same apartment with the same object placements.
Config idx is within 0-6 because the engine's Fetch start-pose table only
covers those entries.
"""
from mani_skill.utils.registration import register_env

from scenes.Apartment.base import RoboTHORFixedBuilder
from scenes.base import BaseSceneEnv


class ApartmentScene03Builder(RoboTHORFixedBuilder):
    """Pinned to RoboTHOR build config 4."""

    BUILD_CONFIG_IDX = 4
    SEED = 303
    START_POS = (-3.95, 2.25)  # open floor inside the layout (canned pose is outside)


@register_env("MikasaApartment03-v0", max_episode_steps=200)
class ApartmentScene03(BaseSceneEnv):
    BUILDER_CLS = ApartmentScene03Builder
