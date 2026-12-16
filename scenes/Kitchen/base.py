"""Shared base for the RoboCasa kitchen scenes in `scenes/Kitchen/`."""

from mani_skill.utils.scene_builder.robocasa.scene_builder import RoboCasaSceneBuilder

from scenes.base import FixedSeedSceneBuilder
from utils.robocasa_utils import parking_pose
from utils.scene_utils import exempt_ds_fetch_from_kitchen


class RoboCasaFixedBuilder(FixedSeedSceneBuilder, RoboCasaSceneBuilder):
    """RoboCasa kitchen pinned to one layout/style config and one seed.

    The build config index encodes the kitchen as ``layout * 12 + style``
    (10 layouts x 12 styles = 120 configs, engine convention). The robot is
    parked 5 m up while the kitchen builds; the builder then writes each
    env's dock pose into the agent's initial pose and ``initialize()`` puts
    the robot back on that dock.
    """

    @staticmethod
    def agent_start_pose(env):
        return parking_pose(env)

    def post_build(self):
        # Let the wheels pass through kitchen fixtures, as RoboCasa's own
        # Fetch does (the engine matches the literal uid "fetch", not
        # "ds_fetch" - see utils.scene_utils.exempt_ds_fetch_from_kitchen).
        exempt_ds_fetch_from_kitchen(
            self.env.agent, self.env.robot_uids, scope="wheels"
        )
