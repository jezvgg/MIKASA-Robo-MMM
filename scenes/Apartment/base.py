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


class RoboTHORTopdownCamera:
    """Viewer camera mixin for the RoboTHOR apartment scenes.

    In these layouts the robot start pose faces a wall/empty space, so the
    over-the-shoulder placement frames nothing (verified: flat renders).
    A top-down view above the robot's start pose frames the whole room.
    """

    def _human_render_camera_placement(self):
        if self.agent is None:
            return None
        import math
        pose = self.agent.robot.get_pose()
        x, y, z = (float(v) for v in pose.p[0])
        qx, qy, qz, qw = (float(v) for v in pose.q[0])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        f0, f1 = math.cos(yaw), math.sin(yaw)
        eye = (x - f0 * 0.3, y - f1 * 0.3, z + 6.0)
        target = (x + f0 * 1.0, y + f1 * 1.0, z)
        return eye, target
