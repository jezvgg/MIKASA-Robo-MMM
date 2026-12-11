import math

import numpy as np
import torch
from mani_skill.utils.geometry.rotation_conversions import axis_angle_to_quaternion
from mani_skill.utils.structs import Actor

def get_actor_size(actor: Actor):
    bodies = np.array([body.get_global_aabb_fast() for body in actor._bodies])
    return (bodies.max(axis=1) - bodies.min(axis=1))[0]

def degree_to_quanterion(x: int = 0, y: int = 0, z: int = 0):
    return axis_angle_to_quaternion(
        torch.Tensor([x * torch.pi / 180, y * torch.pi / 180, z * torch.pi / 180])
    )


def subtract_rect(regions, blocker):
    """Subtract axis-aligned ``[x0, x1, y0, y1]`` blocker from rects."""
    out = []
    bx0, bx1, by0, by1 = blocker
    for r in regions:
        x0, x1, y0, y1 = r
        ix0, ix1 = max(x0, bx0), min(x1, bx1)
        iy0, iy1 = max(y0, by0), min(y1, by1)
        if ix0 >= ix1 or iy0 >= iy1:
            out.append(np.asarray(r, dtype=np.float64))
            continue
        if x0 < ix0:
            out.append(np.asarray([x0, ix0, y0, y1], dtype=np.float64))
        if ix1 < x1:
            out.append(np.asarray([ix1, x1, y0, y1], dtype=np.float64))
        if y0 < iy0:
            out.append(np.asarray([ix0, ix1, y0, iy0], dtype=np.float64))
        if iy1 < y1:
            out.append(np.asarray([ix0, ix1, iy1, y1], dtype=np.float64))
    return out


def exempt_ds_fetch_from_kitchen(agent, robot_uids, *, scope: str = "wheels") -> None:
    """Apply RoboCasa's Fetch kitchen ignore bits to the project's ds_fetch robot.

    `scene_builder.py` matches the uid ``"fetch"``; scenes register ``ds_fetch``, so
    without this the wheels collide with every kitchen fixture. Two scopes exist
    because two families of scenes were tuned separately:

    ``wheels`` (CabinetSearch5, DepthRecall, SameDrawer, SeasonDish): bits 25-30 on
    the wheel links and bit 31 on the base. Arm, head and finger filters are left
    alone; ignoring the kitchen from every link lets the arm pass through counters.

    ``all_links`` (CabinetRetrieval, WaterPlants): bits 25-29 on every collision
    shape of every link.

    Args:
        agent: the env's Fetch agent (``self.agent``); a no-op while it is None.
        robot_uids: ``env.robot_uids``; anything but ``ds_fetch`` is left untouched.
        scope: ``"wheels"`` or ``"all_links"``.

    Example:
        >>> exempt_ds_fetch_from_kitchen(self.agent, self.robot_uids)
    """
    if robot_uids != "ds_fetch" or agent is None:
        return
    if scope == "wheels":
        for link in (agent.l_wheel_link, agent.r_wheel_link):
            for bit in range(25, 31):
                link.set_collision_group_bit(group=2, bit_idx=bit, bit=1)
        agent.base_link.set_collision_group_bit(group=2, bit_idx=31, bit=1)
        return
    if scope == "all_links":
        for link in agent.robot.links:
            for body in link._bodies:
                for shape in body.get_collision_shapes():
                    groups = shape.get_collision_groups()
                    for bit in range(25, 30):
                        groups[2] |= 1 << bit
                    shape.set_collision_groups(groups)
        return
    raise ValueError(f"unknown scope {scope!r}; use 'wheels' or 'all_links'")


def load_pinned_kitchen(
    task,
    *,
    counter_name: str,
    cabinet_name: str,
    door_hinge: str,
    scene_idx,
    exempt_scope: str = "all_links",
):
    """Build the pinned RoboCasa kitchen and resolve its counter, cabinet and door.

    Geometry and initial poses only — `_setup` discards any pose set here. Fixtures are
    looked up by their full group stem because `get_fixture`'s substring fallback draws
    RANDOMLY among matches. The door hinge is resolved strictly, one articulation per
    sub-scene, as ``(articulation, hinge_index_in_qpos)``. The ds_fetch exempt bits are
    applied here, at the point every kitchen scene applies them (right after `build`,
    before any fixture lookup).

    Returns ``(counters, cabinets, door)``.
    """
    from mani_skill.utils.scene_builder.robocasa.scene_builder import RoboCasaSceneBuilder

    from utils.robocasa_utils import require_get_fixture

    builder = RoboCasaSceneBuilder(task)
    task.scene_builder = builder
    if scene_idx is None:
        builder.build()
    else:
        builder.build([scene_idx] * task.num_envs)
    exempt_ds_fetch_from_kitchen(task.agent, task.robot_uids, scope=exempt_scope)

    counters = [
        require_get_fixture(builder, builder.scene_data[i]["fixtures"],
                            counter_name, scene_idx=scene_idx)
        for i in range(task.num_envs)
    ]
    cabinets = [
        require_get_fixture(builder, builder.scene_data[i]["fixtures"],
                            cabinet_name, scene_idx=scene_idx)
        for i in range(task.num_envs)
    ]

    matches = [
        (name, art) for name, art in task.scene.articulations.items()
        if cabinet_name in name
    ]
    assert len(matches) == task.num_envs, (
        f"expected one {cabinet_name!r} articulation per env, found "
        f"{[n for n, _ in matches]!r} for num_envs={task.num_envs}. RoboCasa "
        "builds fixtures per sub-scene; if this ever merges into one batched "
        "articulation, the per-env door write below needs the batched form."
    )
    door = []
    for _name, art in sorted(matches):
        names = [j.name for j in art.get_active_joints()]
        assert door_hinge in names, (_name, names)
        door.append((art, names.index(door_hinge)))
    return counters, cabinets, door


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    """`(b, 4)` quaternion with only a yaw, from `(b,)` angles in radians.

    The caller owns the angles because they have to come from the episode RNG: the
    scenes need the same draw twice (three props, one layout), and `torch.rand` is
    not reproducible from a seed alone (`sapien_env` seeds the torch generator only
    when a seed was passed).
    """
    yaw = torch.as_tensor(yaw, dtype=torch.float32).reshape(-1)
    b = yaw.numel()
    return torch.stack(
        [torch.cos(yaw / 2), torch.zeros(b), torch.zeros(b), torch.sin(yaw / 2)], dim=1
    )


def place_robot_start(task, env_idx, x, y, yaw_deg, jitter,
                      jitter_x, jitter_y, jitter_yaw):
    """Write the episode's jittered start into the Fetch root qpos (joints 0-2).

    Fetch is driven through root_x/root_y/root_z_rotation (`fetch.urdf`), so its
    start pose is those three joints, not `robot.pose`. `jitter` is the `(b, 3)`
    draw in [-1, 1] from the episode RNG: x/y scaled by `jitter_x`/`jitter_y`
    metres, yaw by `jitter_yaw` radians about `yaw_deg`. `x`/`y` may be scalars or
    per-env tensors.
    """
    b = jitter.shape[0]
    x = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
    y = torch.as_tensor(y, dtype=torch.float32).reshape(-1)
    q = task.agent.robot.get_qpos()
    q[env_idx, 0] = (x if x.numel() == b else x.expand(b)) + jitter[:, 0] * jitter_x
    q[env_idx, 1] = (y if y.numel() == b else y.expand(b)) + jitter[:, 1] * jitter_y
    q[env_idx, 2] = math.radians(float(yaw_deg)) + jitter[:, 2] * jitter_yaw
    task.agent.robot.set_qpos(q[env_idx])


def restore_fetch_rest(task, env_idx, *, root_pose=None, qpos=None):
    """Put the robots of `env_idx` on the task's rest keyframe (and a start pose).

    `scene_builder.initialize` restores the robot only when uid == "fetch"
    (scene_builder.py:563-577 compares a literal), and even then to *its* own pose —
    `robot_poses[env_idx]`, a dock at a fixture it picked with `rng.choice`
    (scene_builder.py:528-551) — not to the task's `_robot_start`. Every task therefore
    overwrites it right after; no uid test, as in `burner.py`: this runs after
    `scene_builder.initialize` and is safe and idempotent. (The uid test in
    `_fix_ds_fetch_collision_bits` is a different matter and must stay.)
    """
    if task.agent is None:
        return
    if qpos is None:
        keyframe = task.agent.keyframes["rest"]
        qpos = torch.as_tensor(np.asarray(keyframe.qpos, dtype=np.float32))
    task.agent.robot.set_qpos(qpos.unsqueeze(0).repeat(len(env_idx), 1))
    if root_pose is not None:
        task.agent.robot.set_root_pose(root_pose)
