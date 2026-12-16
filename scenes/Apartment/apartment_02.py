"""Apartment scene 02: AI2THOR RoboTHOR config 2, seed 302.

Fully deterministic: build config idx 2 and SEED 302 are pinned, so
every run rebuilds the same apartment with the same object placements.
Config idx is within 0-6 because the engine's Fetch start-pose table only
covers those entries.
"""
from mani_skill.utils.registration import register_env

from scenes.Apartment.base import RoboTHORFixedBuilder, RoboTHORTopdownCamera
from scenes.base import BaseSceneEnv


class ApartmentScene02Builder(RoboTHORFixedBuilder):
    """Pinned to RoboTHOR build config 2."""

    BUILD_CONFIG_IDX = 2
    SEED = 302


@register_env("MikasaApartment02-v0", max_episode_steps=200)
class ApartmentScene02(RoboTHORTopdownCamera, BaseSceneEnv):
    BUILDER_CLS = ApartmentScene02Builder
