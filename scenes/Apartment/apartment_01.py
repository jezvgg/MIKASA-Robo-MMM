"""Apartment scene 01: AI2THOR RoboTHOR config 0, seed 301.

Fully deterministic: build config idx 0 and SEED 301 are pinned, so
every run rebuilds the same apartment with the same object placements.
Config idx is within 0-6 because the engine's Fetch start-pose table only
covers those entries.
"""
from mani_skill.utils.registration import register_env

from scenes.Apartment.base import RoboTHORFixedBuilder
from scenes.base import BaseSceneEnv


class ApartmentScene01Builder(RoboTHORFixedBuilder):
    """Pinned to RoboTHOR build config 0."""

    BUILD_CONFIG_IDX = 0
    SEED = 301
    START_POS = (-5.25, 2.25)  # open floor inside the layout (canned pose is outside)


@register_env("MikasaApartment01-v0", max_episode_steps=200)
class ApartmentScene01(BaseSceneEnv):
    BUILDER_CLS = ApartmentScene01Builder
