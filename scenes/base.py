"""Shared foundation for the `scenes/` package (Kitchen, Room, Apartment).

Design contract: every scene pins ONE scene-builder configuration and ONE RNG
seed. The same env id always rebuilds the same scene with the same object
poses and the same robot start, which is what a memory benchmark needs before
it needs anything else.

Two pieces live here:

* :class:`FixedSeedSceneBuilder` - pins the build config idx + seed and makes
  the engine's ``fetch``-only scene builders work with the project's
  ``ds_fetch`` robot (a ``Fetch`` subclass sharing the same URDF collision
  bits, so the engine builders are shown the uid ``"fetch"`` only during
  ``initialize()``).
* :class:`BaseSceneEnv` - the ``BaseEnv`` shell every scene derives from:
  ds_fetch agent, no policy cameras, fixed-seed build, exploration-style
  rewards (no task logic yet).
"""

import inspect
import math

import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig

# Registering the benchmark-only robot must happen whenever a scene module is
# loaded (gym.make imports env modules lazily; scenes/__init__ stays
# mani_skill-free so the gymnasium plugin hook cannot import it).
from robots.fetch import DSFetch  # noqa: F401
from mani_skill.utils import sapien_utils
from mani_skill.utils.scene_builder import SceneBuilder
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig


class FixedSeedSceneBuilder(SceneBuilder):
    """Scene builder pinned to a single build configuration and RNG seed.

    Subclasses (one per scene) set:

    ``BUILD_CONFIG_IDX``
        index into the underlying dataset's build configs (RoboCasa's
        120 layout*style combos, ReplicaCAD's scene list, RoboTHOR's list).
    ``SEED``
        episode RNG seed applied before ``build()`` so fixture and object
        placements are reproducible run to run.

    ``build()`` ignores any passed config list and always builds the pinned
    config for every parallel env.
    """

    BUILD_CONFIG_IDX: int = 0
    SEED: int = 0

    def build(self, build_config_idxs=None):
        self.env._set_episode_rng(
            self.SEED, torch.arange(self.env.num_envs, device=self.env.device)
        )
        super().build([self.BUILD_CONFIG_IDX] * self.env.num_envs)

    def initialize(self, env_idx, init_config_idxs=None):
        # The engine's ReplicaCAD / AI2THOR / RoboCasa builders only accept
        # the "fetch" uid in initialize(); ds_fetch shares Fetch's URDF and
        # collision bits, so present it as "fetch" for the duration.
        uid = self.env.robot_uids
        if uid == "ds_fetch":
            self.env.robot_uids = "fetch"
        try:
            if "init_config_idxs" in inspect.signature(super().initialize).parameters:
                super().initialize(env_idx, init_config_idxs)
            else:
                super().initialize(env_idx)
        finally:
            self.env.robot_uids = uid

    def post_build(self):
        """Hook called by the env right after build(); no-op by default."""


class BaseSceneEnv(BaseEnv):
    """Base for the fixed-seed scene environments in `scenes/`.

    Subclasses set ``BUILDER_CLS`` to their per-scene builder class. Follows
    the engine's `SceneManipulationEnv` lifecycle (build once, initialize per
    episode, exploration rewards) with the project's ds_fetch conventions:
    no policy cameras (the VLA contract owns them) and the agent placed at the
    builder's chosen start pose.
    """

    SUPPORTED_ROBOTS = ["ds_fetch"]

    #: Per-scene builder class; set in every concrete scene.
    BUILDER_CLS: type[FixedSeedSceneBuilder] = None

    def __init__(
        self,
        *args,
        robot_uids="ds_fetch",
        scene_builder_cls=None,
        num_envs=1,
        reconfiguration_freq=None,
        **kwargs,
    ):
        if scene_builder_cls is None:
            scene_builder_cls = self.BUILDER_CLS
        if isinstance(scene_builder_cls, type):
            scene_builder_cls = scene_builder_cls(self)
        self.scene_builder = scene_builder_cls
        if reconfiguration_freq is None:
            reconfiguration_freq = 1 if num_envs == 1 else 0
        super().__init__(
            *args,
            robot_uids=robot_uids,
            reconfiguration_freq=reconfiguration_freq,
            num_envs=num_envs,
            **kwargs,
        )

    @property
    def _default_sim_config(self):
        # Scene-dataset scenes are heavy (many static convex pieces); match
        # the engine's SceneManipulationEnv budget.
        return SimConfig(
            spacing=50,
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25,
                max_rigid_patch_count=2**21,
                max_rigid_contact_count=2**23,
            ),
        )

    def _load_lighting(self, options: dict):
        if self.scene_builder.builds_lighting:
            return
        return super()._load_lighting(options)

    def _load_agent(self, options: dict):
        builder = self.scene_builder
        if hasattr(builder, "agent_start_pose"):
            initial = builder.agent_start_pose(self)
        else:
            initial = builder.robot_initial_pose
        super()._load_agent(options, initial)

    def _load_scene(self, options: dict):
        self.scene_builder.build()
        self.scene_builder.post_build()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.scene_builder.initialize(env_idx)

    def evaluate(self) -> dict:
        return dict()

    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs=obs, action=action, info=info)

    @property
    def _default_sensor_configs(self):
        """No policy cameras: the VLA contract owns the reference cameras."""
        return []

    @property
    def _default_human_render_camera_configs(self):
        """Over-the-shoulder viewer camera, so ``render_mode='human'``/
        ``'rgb_array'`` and ``--record-dir`` have something to render.

        The fixed room-level pose used before framed nothing on the
        AI2THOR scenes (the robot and the whole scene sit behind it). The
        camera is now placed behind and above the robot's start pose,
        looking along its facing direction, which puts whatever the scene
        puts in front of the robot into frame in every layout.
        """
        placement = self._human_render_camera_placement()
        if placement is None:
            eye, target = (2.5, -2.5, 3.0), (0.0, 0.0, 0.0)
        else:
            eye, target = placement
        pose = sapien_utils.look_at(list(eye), list(target))
        return [CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)]

    def _human_render_camera_placement(self):
        """(eye, target) for the viewer camera, derived from the robot's
        start pose: behind and above it, looking along its facing
        direction. Overridable per scene; ``None`` falls back to a fixed
        room-level pose."""
        if self.agent is None:
            return None
        pose = self.agent.robot.get_pose()
        x, y, z = (float(v) for v in pose.p[0])
        qx, qy, qz, qw = (float(v) for v in pose.q[0])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        fwd = (math.cos(yaw), math.sin(yaw), 0.0)
        eye = (x - fwd[0] * 1.2, y - fwd[1] * 1.2, z + 1.6)
        target = (x + fwd[0] * 3.0, y + fwd[1] * 3.0, z + 0.6)
        return eye, target
