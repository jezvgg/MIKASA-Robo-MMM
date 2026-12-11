import numpy as np
import mplib

from robots.fetch.actions import base_cmd as _base_cmd
from robots.fetch.root_frame import _wrap_pi


def heading(agent) -> float:
    """World yaw of the robot base's x-axis, in radians."""
    matrix = agent.base_link.pose.sp.to_transformation_matrix()
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def move_torso_to(env, planner, target_height, total_steps=100, vis=False,
                  arm_action=None, gripper_action=None, hold_steps=0,
                  settle_tolerance=None):
    """Drive the lift joint to `target_height` (absolute), then optionally hold.

    The ramp starts at the MEASURED height and is the one torso primitive: a
    relative drop is `lower_torso_smooth`, an instantaneous set with a hold is
    `retract_arm_lift_torso`. The arm is held at `arm_action` (default: the measured
    arm) and the base at zero velocity, so only the lift joint moves.

    Args:
        hold_steps: extra steps commanded at the target after the ramp.
        settle_tolerance: with `hold_steps`, stop holding as soon as the measured
            height is within this distance of the target instead of using all of them.

    Returns:
        float: the measured lift height after the motion, and the planner world is
        re-synced (`update_from_simulation`).
    """
    unw_env = env.unwrapped
    agent = unw_env.agent
    body = agent.controller.controllers["body"]
    if arm_action is None:
        arm_action = agent.controller.controllers["arm"].qpos[0].cpu().numpy()
    arm_action = np.asarray(arm_action)
    if gripper_action is None:
        gripper_action = planner.gripper_state
    body_start = body.qpos[0].cpu().numpy().copy()
    start = float(body_start[2])
    target = float(target_height)
    total_steps = max(1, int(total_steps))

    def command(height):
        body_action = body_start.copy()
        body_action[2] = height
        planner._step(planner._compose(arm_action, body_action, _base_cmd()))
        if vis and hasattr(unw_env, "render_human"):
            unw_env.render_human()
        return bool(planner.truncated)

    for step in range(total_steps):
        if command(start + (target - start) * (step + 1) / total_steps):
            break
    if hold_steps:
        hold_torso_at(
            env, planner, target, max_steps=hold_steps, tolerance=settle_tolerance,
            arm_action=arm_action, gripper_action=gripper_action, vis=vis,
        )

    planner.planner.update_from_simulation()
    return float(body.qpos[0, 2])


def hold_torso_at(env, planner, target_height, max_steps=80, tolerance=None,
                  stable_steps=1, arm_action=None, gripper_action=None, vis=False):
    """Command the torso at `target_height` until settled, or `max_steps` run out.

    `tolerance` is the settle window on the MEASURED height and `stable_steps` the
    number of consecutive ticks inside it the loop demands (1 = accept the first);
    without `tolerance` the torso is held for every step without an early exit.

    Returns:
        dict: `steps` taken, final `error_m`, and whether it `converged`.
    """
    unw_env = env.unwrapped
    agent = unw_env.agent
    body = agent.controller.controllers["body"]
    if arm_action is None:
        arm_action = agent.controller.controllers["arm"].qpos[0].cpu().numpy()
    arm_action = np.asarray(arm_action)
    if gripper_action is None:
        gripper_action = planner.gripper_state
    target = float(target_height)
    body_action = body.qpos[0].cpu().numpy().copy()
    body_action[2] = target
    action = planner._compose(arm_action, body_action, _base_cmd())
    stable = steps = 0
    for _ in range(max(0, int(max_steps))):
        error = abs(float(body.qpos[0][2]) - target)
        stable = stable + 1 if tolerance is not None and error <= tolerance else 0
        if stable >= stable_steps:
            break
        planner._step(action)
        steps += 1
        if vis and hasattr(unw_env, "render_human"):
            unw_env.render_human()
        if planner.truncated:
            break
    error = abs(float(body.qpos[0][2]) - target)
    return {"steps": steps, "error_m": error,
            "converged": bool(tolerance is not None and error <= tolerance)}


def lower_torso_smooth(env, planner, target_drop=0.17, total_steps=100, vis=False,
                       arm_action=None, gripper_action=None):
    """Lower the torso by `target_drop` from its measured height (see `move_torso_to`)."""
    body = env.unwrapped.agent.controller.controllers["body"]
    start = float(body.qpos[0][2])
    return move_torso_to(env, planner, start - float(target_drop), total_steps=total_steps,
                         vis=vis, arm_action=arm_action, gripper_action=gripper_action)


def retract_arm_lift_torso(env, planner, lift_amount=0.15, total_steps=40, vis=False,
                           arm_action=None, gripper_action=None):
    """Set the torso `lift_amount` higher at once and hold it for `total_steps` steps."""
    body = env.unwrapped.agent.controller.controllers["body"]
    start = float(body.qpos[0][2])
    return move_torso_to(env, planner, start + float(lift_amount), total_steps=1,
                         vis=vis, arm_action=arm_action, gripper_action=gripper_action,
                         hold_steps=max(0, int(total_steps) - 1))

def align_arm_over_target(env, planner, source_pos, target_pos, vis=False):
    """
    Align arm horizontally by calculating delta dx, dy between source and target positions.
    """
    unwenv = env.unwrapped
    agent = unwenv.agent
    dx = target_pos[0] - source_pos[0]
    dy = target_pos[1] - source_pos[1]

    if np.hypot(dx, dy) > 0.005:
        print(f"Correction needed: dx={dx:.4f}, dy={dy:.4f}")
        current_tcp_pose = agent.tcp.pose.sp
        target_tcp_p = current_tcp_pose.p.copy()
        target_tcp_p[0] += dx
        target_tcp_p[1] += dy

        result = planner.planner.plan_screw(
            mplib.Pose(target_tcp_p, current_tcp_pose.q),
            planner.robot.get_qpos().cpu().numpy()[0],
            time_step=planner.base_env.control_timestep,
            masked_joints=[True, True, True, False] + [False]*11
        )
        if result["status"] == "Success":
            planner.follow_path(result)
        else:
            print("[WARNING] Alignment screw failed:", result["status"])
        planner.planner.update_from_simulation()

    if hasattr(planner, "render_wait"):
        planner.render_wait()

def rotate_base_to(env, planner, dir_world, max_rot=300, rot_gain=1.2,
                   rot_cap=0.25, align_deg=4):
    """Rotate the base in place until its x-axis aligns with dir_world.
    Velocity control of the yaw joint is linear and reliable (unlike the
    x/y translation joints)."""
    unwenv = env.unwrapped
    agent = unwenv.agent
    arm_action = agent.controller.controllers["arm"].qpos[0].cpu().numpy()
    body_action = agent.controller.controllers["body"].qpos[0].cpu().numpy().copy()
    dt = np.asarray(dir_world, dtype=float).copy()
    dt[2] = 0.0
    n = np.linalg.norm(dt)
    if n < 1e-6:
        return
    dt /= n
    for _ in range(max_rot):
        xa = agent.base_link.pose.sp.to_transformation_matrix()[:3, 0]
        xa[2] = 0.0
        nx = np.linalg.norm(xa)
        if nx < 1e-6:
            return
        xa /= nx
        # UNWRAPPED error: the shortest wrapped path can jam the yaw joint at
        # its +-180 deg seam (root frame) and freeze the base mid-rotation
        # (verified: the -164 deg path from world -166 froze the base at +164).
        # Monotonic rotation stays in-range and always reaches the target.
        he = np.arctan2(dt[1], dt[0]) - np.arctan2(xa[1], xa[0])
        aligned = abs(_wrap_pi(he)) < np.deg2rad(align_deg)
        if aligned:
            for _ in range(30):
                env.step(planner._compose(arm_action, body_action, _base_cmd()))
            break
        base_action = _base_cmd(yaw=float(np.clip(rot_gain * he, -rot_cap, rot_cap)))
        env.step(planner._compose(arm_action, body_action, base_action))
    planner.planner.update_from_simulation()


#: Older planners import the private spelling; there is one implementation.
_rotate_base_to = rotate_base_to

def _current_object_pos(env, planner):
    """Re-read the tracked object's live world position from the simulation.
    Uses the PlannerLogger registry (env._objs: name -> (handle, file));
    returns None if nothing is tracked."""
    objs = getattr(env, "_objs", None)
    if not objs:
        return None
    for handle, _f in objs.values():
        try:
            return np.asarray(handle.pose.sp.p, dtype=float).copy()
        except Exception:
            continue
    return None


def _velocity_segment(env, planner, target_pos, arm_action, body_action,
                      gripper_action, speed=0.18, max_bursts=80,
                      burst_steps=6, dead_move=0.01,
                      max_steps=3000, min_improve=0.01, stall_bursts=20,
                      initial_backward=False, target_yaw=None, tol=0.12,
                      y_guard=True, x_min=0.35):
    """Drive world target with turn → forward/backward → turn-back."""
    agent = env.unwrapped.agent
    target = np.asarray(target_pos, dtype=float).copy()
    target[2] = 0.0

    def position():
        return agent.base_link.pose.sp.p.copy()[:2]

    def stop():
        action = np.hstack([arm_action, gripper_action, body_action, _base_cmd()])
        for _ in range(30):
            env.step(action)

    start_heading = heading(agent)
    base = position()
    delta = target[:2] - base
    dist = float(np.linalg.norm(delta))
    if dist <= tol:
        stop()
        planner.planner.update_from_simulation()
        return 0

    bearing = float(np.arctan2(delta[1], delta[0]))
    reverse = bool(
        initial_backward or abs(_wrap_pi(bearing - start_heading)) > np.pi / 2
    )
    drive_bearing = bearing + (np.pi if reverse else 0.0)
    rotate_base_to(env, planner, np.array([np.cos(drive_bearing), np.sin(drive_bearing), 0.0]))

    best_dist = dist
    stalled = 0
    steps = 0
    for _ in range(max_bursts):
        base = position()
        delta = target[:2] - base
        dist = float(np.linalg.norm(delta))
        if dist <= tol:
            break
        if y_guard and base[1] > -0.95 and delta[1] >= -0.02:
            break
        if base[0] > 3.6 or base[0] < x_min:
            break
        drive_bearing = float(np.arctan2(delta[1], delta[0])) + (np.pi if reverse else 0.0)
        if abs(_wrap_pi(drive_bearing - heading(agent))) > np.deg2rad(8):
            rotate_base_to(env, planner, np.array([np.cos(drive_bearing), np.sin(drive_bearing), 0.0]))
        forward = min(speed, 1.5 * dist) * (-1.0 if reverse else 1.0)
        action = np.hstack([arm_action, gripper_action, body_action, _base_cmd(forward)])
        count = max(1, min(burst_steps, int(burst_steps * dist / 0.25)))
        for _ in range(count):
            env.step(action)
        steps += count
        new_dist = float(np.linalg.norm(target[:2] - position()))
        if new_dist < best_dist - min_improve:
            best_dist = new_dist
            stalled = 0
        else:
            stalled += 1
        if new_dist < tol:
            break
        if np.linalg.norm(target[:2] - base) < dead_move:
            stalled += 2
        if stalled >= stall_bursts or steps >= max_steps:
            break

    final_heading = target_yaw if target_yaw is not None else start_heading
    rotate_base_to(env, planner, np.array([np.cos(final_heading), np.sin(final_heading), 0.0]))
    stop()
    planner.planner.update_from_simulation()
    dist = float(np.linalg.norm(target[:2] - position()))
    yaw_ok = target_yaw is None or abs(_wrap_pi(target_yaw - heading(agent))) < np.deg2rad(8)
    return 0 if dist <= tol and yaw_ok else -1



def _yaw_sweep_with_pass_check(env, planner, bearing, plate_center, *,
                               target_obj=None, rot_cap=0.12,
                               align_deg=6.0, pass_dxy=0.09,
                               max_steps=300):
    """Rotate the base toward `bearing` in small increments, checking the held
    vegetable's horizontal distance to the plate after EVERY increment.

    The vegetable rides on an orbit of ~0.58 m around the base; whenever the
    plate lies close to that orbit, the yaw sweep carries the vegetable right
    over it. Catching the pass here avoids long arm alignments at the
    workspace edge later.

    Returns True if the sweep caught a veg-over-plate pass (dxy <= pass_dxy),
    False otherwise (aligned without a pass, or the vegetable dropped)."""
    unwenv = env.unwrapped
    agent = unwenv.agent
    arm_action = agent.controller.controllers["arm"].qpos[0].cpu().numpy()
    body_action = agent.controller.controllers["body"].qpos[0].cpu().numpy().copy()
    gripper_action = planner.gripper_state

    def veg_plate_dxy():
        o = (
            np.asarray(target_obj.pose.sp.p, dtype=float)
            if target_obj is not None
            else _current_object_pos(env, planner)
        )
        if o is None:
            return None
        return float(np.linalg.norm(np.asarray(plate_center)[:2] - o[:2]))

    tgt = float(np.arctan2(bearing[1], bearing[0]))
    for _ in range(max_steps):
        dxy = veg_plate_dxy()
        if dxy is not None and dxy <= pass_dxy:
            return True
        e = _wrap_pi(tgt - heading(agent))
        if abs(e) < np.deg2rad(align_deg):
            return False
        va = float(np.clip(0.9 * e, -rot_cap, rot_cap))
        env.step(np.hstack([arm_action, gripper_action, body_action,
                            _base_cmd(yaw=va)]))
    return False


def _drive_base_chunk(planner, target_base_pos, *, speed_scale=0.35):
    """One base-translation chunk planned as a TCP screw (base + torso + arm
    free - the arm tracks the target smoothly so the held object rides
    stably) and executed SLOWLY through the base velocity channel.

    follow_moving_forward feeds the path velocities straight into the base
    velocity controller; unscaled TOPP profiles reach ~1 m/s, and a jolt like
    that rips a shallow fingertip-pinch vegetable out of the gripper."""
    agent = planner.base_env.agent
    tcp_pose = agent.tcp.pose.sp
    base_link_pose = agent.base_link.pose.sp
    delta = np.asarray(target_base_pos, dtype=float) - base_link_pose.p
    delta[2] = 0.0
    target_tcp = mplib.Pose(p=tcp_pose.p + delta, q=tcp_pose.q)
    mask = [True, True, True] + [False] + [True] * 11
    try:
        result = planner.planner.plan_screw(
            target_tcp, planner.robot.get_qpos().cpu().numpy()[0],
            time_step=planner.base_env.control_timestep, masked_joints=mask)
    except Exception:
        return -1
    if not str(result.get("status", "")).startswith("Success"):
        return -1
    if "velocity" in result:
        v = result["velocity"] * speed_scale
        # smooth the TOPP start/stop spikes (moving average, sum preserved):
        # raw profiles jump ~1 m/s between steps and jolt the held vegetable
        k = np.ones(5) / 5.0
        for c in range(v.shape[1]):
            v[:, c] = np.convolve(v[:, c], k, mode="same")
        if len(v) > 1:  # convolution sags the edges - restore them
            v[0] = v[1]
            v[-1] = v[-2]
        result["velocity"] = v
    planner.follow_moving_forward(result)
    return 0




def drive_base_to_object_target(env, planner, current_obj_pos, target_obj_pos,
                                margin=0.04, yaw_sweep=True, screw=True, vtol=0.12):
    """Transport a grasped object from current_obj_pos to target_obj_pos.

    The carried object is rigid in the base frame, so ANY base rotation sweeps
    it along an arc. The safe sequence is therefore: (1) rotate the base in
    place to face the transfer direction (the object only spins), then
    (2) translate straight forward while re-measuring the remaining offset -
    no rotation happens while translating.
    """
    unwenv = env.unwrapped
    agent = unwenv.agent
    base_pos_world = agent.base_link.pose.sp.p.copy()

    delta_world = np.asarray(target_obj_pos, dtype=float) - np.asarray(current_obj_pos, dtype=float)
    delta_world[2] = 0.0
    dist = np.linalg.norm(delta_world)
    if dist <= 1e-3:
        return
    dir_world = delta_world / dist
    base_target_pos = base_pos_world + dir_world * (dist + margin)

    print(f"[INFO] Transport: base {np.round(base_pos_world, 3)} -> "
          f"{np.round(base_target_pos, 3)} (object move {dist:.3f} m)")

    # 1) rotate in place toward the transfer direction, sweeping the held
    #    object on its orbit: if the sweep carries it over the plate, stop
    #    immediately (the caller lowers and releases without further driving)
    #    yaw_sweep=False skips these rotations; every base rotation swings the
    #    held vegetable (inertia pulls it out of the fingers - observed
    #    mid-transport drops).
    if yaw_sweep and _yaw_sweep_with_pass_check(env, planner, dir_world, target_obj_pos):
        planner.planner.update_from_simulation()
        return
    planner.planner.update_from_simulation()

    # 2) translate straight forward; re-measure the object offset each chunk so
    #    small drifts are corrected without any further base rotation
    unwenv = env.unwrapped
    agent = unwenv.agent
    arm_action = agent.controller.controllers["arm"].qpos[0].cpu().numpy()
    body_action = agent.controller.controllers["body"].qpos[0].cpu().numpy().copy()
    gripper_action = planner.gripper_state
    for _ in range(20):
        obj_now = _current_object_pos(env, planner)
        if obj_now is None:
            break
        rem = np.asarray(target_obj_pos, dtype=float) - obj_now
        rem[2] = 0.0
        rem_dist = np.linalg.norm(rem)
        if rem_dist < 0.04:
            break
        # the held veg orbits the base and repeatedly sweeps past the target
        # mid-drive; stop as soon as it is over the plate (within the release
        # radius) - overshoot beyond this is caught by the yaw-sweep pass
        # check below, so driving closer is safe
        if rem_dist < 0.10:
            break
        # re-align the base heading to the CURRENT bearing with a yaw sweep
        # that watches for a veg-over-plate pass on every increment (the
        # sweep stops the moment the veg passes over the plate)
        if yaw_sweep and _yaw_sweep_with_pass_check(env, planner, rem / rem_dist,
                                                    target_obj_pos):
            break
        sp = agent.base_link.pose.sp
        base_p = sp.p.copy()
        base_p[2] = 0.0
        # drive the base along the remaining object direction (the held object
        # is rigid in the base frame); the screw translates reliably when the
        # heading is aligned, the axis velocity drive is the fallback. The
        # Clamp the waypoint south of the counter front (front face at
        # y=-0.65 minus the ~0.35 m base radius) or the base wedges into it.
        waypoint = base_p + rem / rem_dist * min(rem_dist, 0.5)
        # the mplib screw fails EXACTLY on pure -x motions: perturb the
        # waypoint in y to break the degeneracy (5 cm, re-measured next chunk).
        # The perturb must be applied BEFORE the clamp - applied after, it
        # pushes the waypoint north of the -1.0 guard and wedges the base into
        # the counter front (face at y=-0.65).
        waypoint[1] = min(waypoint[1] + 0.05, -1.0)
        if screw:
            res = _drive_base_chunk(planner, waypoint)
            if res == -1:
                print("[INFO] Transport: screw segment failed, using axis velocity drive")
                res = _velocity_segment(env, planner, waypoint, arm_action,
                                        body_action, gripper_action, speed=0.18,
                                        tol=vtol)
                if res == -1:
                    print("[INFO] Transport: giving up at", base_p)
                    break
        else:
            # velocity-only: the screw replans the ARM while the base moves,
            # and the moving fingers let a smooth vegetable slip out (observed
            # mid-transport drops). The velocity drive keeps the arm frozen.
            res = _velocity_segment(env, planner, waypoint, arm_action,
                                    body_action, gripper_action, speed=0.18,
                                    tol=vtol)
            if res == -1:
                print("[INFO] Transport: giving up at", base_p)
                break
        planner.planner.update_from_simulation()
