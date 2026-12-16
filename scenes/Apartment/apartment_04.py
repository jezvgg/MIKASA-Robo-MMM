"""Apartment scene 04: AI2THOR RoboTHOR config 6, seed 304.

Fully deterministic: build config idx 6 and SEED 304 are pinned, so
every run rebuilds the same apartment with the same object placements.
Config idx is within 0-6 because the engine's Fetch start-pose table only
covers those entries.
"""
from mani_skill.utils.registration import register_env

from scenes.Apartment.base import RoboTHORFixedBuilder
from scenes.base import BaseSceneEnv


class ApartmentScene04Builder(RoboTHORFixedBuilder):
    """Pinned to RoboTHOR build config 6."""

    BUILD_CONFIG_IDX = 6
    SEED = 304
    START_POS = (-5.7, 1.2)  # open floor inside the layout (canned pose is outside)


@register_env("MikasaApartment04-v0", max_episode_steps=200)
class ApartmentScene04(BaseSceneEnv):
    BUILDER_CLS = ApartmentScene04Builder
