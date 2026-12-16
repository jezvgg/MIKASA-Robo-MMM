"""Shared base for the AI2THOR apartment scenes in `scenes/Apartment/`."""

from mani_skill.utils.scene_builder.ai2thor.variants import RoboTHORSceneBuilder

from scenes.base import FixedSeedSceneBuilder


class RoboTHORFixedBuilder(FixedSeedSceneBuilder, RoboTHORSceneBuilder):
    """AI2THOR RoboTHOR apartment pinned to one scene config and one seed.

    ``BUILD_CONFIG_IDX`` indexes the RoboTHOR config list (75 scenes). The
    engine's initialize() only knows start poses for config idx 0-6
    (FETCH_BUILD_CONFIG_IDX_TO_START_POS), so apartment scenes must pin an
    idx in that range. Those canned poses do not lie inside every layout's
    walls (the robot ends up outside the apartment), so subclasses pin an
    in-room ``START_POS`` and the builder moves the robot there after the
    engine's initialize().
    """

    #: (x, y) robot start inside the apartment, or None to keep the engine's
    #: per-config table.
    START_POS = None
    START_YAW = 0.0

    def initialize(self, env_idx, init_config_idxs=None):
        super().initialize(env_idx, init_config_idxs)
        if self.START_POS is None:
            return
        import math

        import torch

        from mani_skill.utils.structs.pose import Pose

        n = len(env_idx)
        x, y = self.START_POS
        yaw = self.START_YAW
        p = torch.tensor([[x, y, 0.02]] * n, device=self.env.device)
        q = torch.tensor(
            [[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]] * n,
            device=self.env.device,
        )
        self.env.agent.robot.set_pose(Pose.create_from_pq(p=p, q=q))

