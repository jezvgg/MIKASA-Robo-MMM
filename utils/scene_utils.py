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
