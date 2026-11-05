"""The Fetch drive stack exactly as the recorded TakeItBack and Veggie episodes ran it.

This is the recorded behaviour, not a copy of the recorded file: `robots/fetch/extand.py`
carries the same class with newer hardening, and only the seven pieces below differ from
commit `4119aa4` -- the collection run whose sha256 the datasets' provenance pins.
Inherited pieces whose difference is a new optional argument with a default that keeps the
old behaviour (`drive_straight(hold_pose=..., v_floor=..., v_end=...)`, the noise attributes
in `__init__`, and the `hold_head` docstring) are deliberately not overridden.
"""

from __future__ import annotations

from robots.fetch.extand import *  # noqa: F401,F403  (the public names the tests use)
from robots.fetch.extand import (
    HeldBodies,
    PLANNING_TIME,
    RRT_BASE_MASK,
    RRT_RANGE,
    _MASK_UNSET,
    _report_rrt_pose,
    _rrt_base_defaults,
    deque,
    mplib,
    new_contacts,
    np,
    refine_should_stop,
    sapien,
    sweep_yaw,
    to_sapien_pose,
    yaw_path,
)
from robots.fetch.extand import FetchMotionPlanningSapienSolver as _RecordedLineage


class FetchMotionPlanningSapienSolver(_RecordedLineage):
    """The solver the recorded episodes drove, byte for byte where it differs."""

    def move_to_pose_with_RRTConnect(
        self,
        pose: sapien.Pose,
        dry_run: bool = False,
        refine_steps: int = 0,
        mask=_MASK_UNSET,
        n_init_qpos=20,
        base_free: bool = False,
        disable_lift_joint: bool = False,
    ):
        """RRTConnect to `pose`, with the base masked out of the reach by default.

        See `RRT_BASE_MASK`: `base_free=True` is the old behaviour, and an explicit `mask=`
        still wins over both.
        """
        mask, fixed = _rrt_base_defaults(mask, base_free)
        if disable_lift_joint:
            mask = list(RRT_BASE_MASK if mask is None else mask)
            mask[3] = True
            if fixed is not None:
                fixed = sorted(set(fixed) | {3})
        pose = to_sapien_pose(pose)
        if self.grasp_pose_visual is not None:
            self.grasp_pose_visual.set_pose(pose)
        pose = mplib.Pose(p=pose.p, q=pose.q)
        result = self.planner.plan_pose(
            pose,
            self.robot.get_qpos().cpu().numpy()[0],
            time_step=self.base_env.control_timestep,
            # use_point_cloud=self.use_point_cloud,
            wrt_world=True,
            verbose=True,
            planning_time=PLANNING_TIME,
            rrt_range=RRT_RANGE,
            simplify=True,
            mask=mask,
            n_init_qpos=n_init_qpos,
            fixed_joint_indices=fixed,
        )
        if result["status"] != "Success":
            print(result["status"])
            self.render_wait()
            return -1
        _report_rrt_pose(self, result, mask)
        self.render_wait()
        if dry_run:
            return result
        return self.follow_path(result, refine_steps=refine_steps)

    def _compose(self, arm_target, body_target, base_action):
        """One env action from ABSOLUTE arm and body targets, in the env's control mode.

        Every primitive of this class computes what it wants the joints AT — the next
        knot of a plan, the measured pose to hold, a head target — and hands it here.
        In `pd_joint_pos` that is the action. In `pd_joint_delta_pos` the action is
        `(target - measured) / step`, clipped to [-1, 1]: holding is a zero, a knot
        within one step of the arm is reached exactly, a farther one is approached at
        the controller's rate (the caller's refinement loop keeps re-issuing it). The
        measured pose is read here, at the step, never cached (the delta controller
        anchors to the pose of the step it is applied on). The absolute form is kept
        for the tape (`start_tape`), whatever the mode.

        Args:
            arm_target: (7,) absolute arm joint targets, in the arm controller's order.
            body_target: (3,) absolute [head_pan, head_tilt, torso_lift].
            base_action: (2,) normalized base velocities [forward, yaw].

        Returns:
            the (13,) action for `env.step`.

        Example:
            >>> a = planner._compose(arm_q, np.array([0.0, 0.0, torso]), np.zeros(2))  # doctest: +SKIP
        """
        arm_target = np.asarray(arm_target, dtype=np.float64).reshape(-1)
        body_target = np.asarray(body_target, dtype=np.float64).reshape(-1)
        base_action = np.asarray(base_action, dtype=np.float64).reshape(-1).copy()
        base_action[np.abs(base_action) < 1e-6] = 0.0
        self._last_abs = np.hstack([arm_target, self.gripper_state, body_target, base_action])
        return self._from_abs(self._last_abs)

    def _from_abs(self, vec):
        """The action for the env's control mode from the ABSOLUTE form
        `[arm targets, gripper, body targets, base velocities]` (a tape entry)."""
        vec = np.asarray(vec, dtype=np.float64).reshape(-1).copy()
        # The base slots are normalized velocities in every mode, and the planned base
        # speed can exceed the controller's 1 m/s (mplib's TOPP on the base joints:
        # 1.16 on CabinetSearch seed 2100). ManiSkill clips them on the way in; clipping
        # here makes the RECORDED action the executed one (the dataset check reads
        # `|a| <= 1`), nothing else changes.
        vec[-2:] = np.clip(vec[-2:], -1.0, 1.0)
        vec[-2:][np.abs(vec[-2:]) < 1e-6] = 0.0
        mode = self.control_mode
        if mode == "pd_joint_pos":
            return vec
        if mode == "pd_joint_delta_pos":
            arm_ctrl = self.env_agent.controller.controllers["arm"]
            body_ctrl = self.env_agent.controller.controllers["body"]
            n_arm = len(arm_ctrl.config.joint_names)
            n_body = len(body_ctrl.config.joint_names)
            arm_target, grip = vec[:n_arm], vec[n_arm:n_arm + 1]
            body_target, base = vec[n_arm + 1:n_arm + 1 + n_body], vec[n_arm + 1 + n_body:]
            arm_q = arm_ctrl.qpos[0].cpu().numpy().astype(np.float64)
            body_q = body_ctrl.qpos[0].cpu().numpy().astype(np.float64)
            arm = np.clip((arm_target - arm_q) / self._delta_step(arm_ctrl), -1.0, 1.0)
            body = np.clip((body_target - body_q) / self._delta_step(body_ctrl), -1.0, 1.0)
            return np.hstack([arm, grip, body, base])
        raise NotImplementedError(f"{type(self).__name__} composes actions for "
                                  f"{self.COMPOSE_MODES}, not {mode!r}")

    def _hold_targets(self, head_zero: bool = True):
        """The measured arm pose and body pose, as ABSOLUTE targets to hold; the head
        at zero when `head_zero` (the drives' convention since the fork: the head is
        parked while the base moves)."""
        arm = self.env_agent.controller.controllers["arm"].qpos[0].cpu().numpy().astype(np.float64)
        body = self.env_agent.controller.controllers["body"].qpos[0].cpu().numpy().astype(np.float64)
        if head_zero:
            body[0] = body[1] = 0.0
        return arm, body

    def turn_in_place(self, target_view_vec, omega: float = 0.6, tol: float = 0.03,
                      max_steps=None, stop_when=None):
        """Spin the base to face `target_view_vec`, unplanned — the twin of `drive_straight`.

        The closing dock needs this and nothing else does: W20a measured the search
        round's ladder ARRIVING at the measured rung (3.2, -1.1) on 4/4 seeds while
        `drive_base`'s own view rotation refused every time on the rotate-sweep
        phantom (`forearm_roll/wrist_flex <-> microwave door` a metre away, the
        K109/K111-filed hallucination), leaving the fist pointing 100 deg off the
        panel — the push then moved the door by 0.05 rad instead of closing it.
        `rotate_base_z` cannot help: its sweep is exactly what hallucinates.

        So: no plan, no sweep. Each step re-commands the arm and torso at their
        *measured* qpos (the compliant hold, K104), re-emits `self.gripper_state`,
        and drives the base's omega channel toward the shortest wrapped angle to the
        goal heading, slowing inside 4x`tol` so the stop is not overshot. The base
        rotates about its own axis, so a folded arm sweeps a fixed circle the caller
        has already measured clear.

        Args:
            target_view_vec: world direction to face (xy used; z ignored).
            omega: spin rate magnitude, rad/s (0.6 ~ 34 deg/s; the channel is
                normalized to +-3.14 rad/s and the scale is read from the config).
            tol: stop once the heading is within this many radians of the goal.
            max_steps: hard cap; None = `ceil(pi / (omega * control_dt)) * 2 + 20`
                (a half turn is the worst case, twice over, plus the ramp).
            stop_when: nullary callable; truthy stops the turn after that step.

        Returns:
            The last gym 5-tuple (or the guard's last step when already truncated);
            -1 only when no step was ever taken.

        Example:
            >>> res = solver.turn_in_place(np.array([0.0, 1.0, 0.0]))   # doctest: +SKIP
            >>> if res == -1: return res                                # doctest: +SKIP
        """
        if self.truncated:
            return self._guard.last_step
        cfg = self.env_agent.controller.controllers["base"].config
        assert getattr(cfg, "normalize_action", False) and float(cfg.upper[0]) == 1.0, (
            f"turn_in_place assumes the ds_fetch base channel shape; got "
            f"normalize_action={getattr(cfg, 'normalize_action', None)} upper={cfg.upper}")
        omega_scale = float(cfg.upper[1])
        goal = np.asarray(target_view_vec, dtype=np.float64).reshape(-1)[:2]
        if float(np.linalg.norm(goal)) < 1e-9:
            print("[turn_in_place] target_view_vec is zero; nothing to face")
            return -1
        goal_yaw = float(np.arctan2(goal[1], goal[0]))
        speed = abs(float(omega))
        if max_steps is None:
            dt = float(self.base_env.control_timestep)
            max_steps = int(np.ceil(np.pi / max(speed * dt, 1e-9))) * 2 + 20
        out = self._guard.last_step
        reason = "max-steps"
        err = np.pi
        i = -1
        for i in range(int(max_steps)):
            yaw = float(self.robot.get_qpos().cpu().numpy()[0][2])
            err = float((goal_yaw - yaw + np.pi) % (2 * np.pi) - np.pi)
            if abs(err) <= tol:
                reason = "aimed"
                break
            arm_action, body_action = self._hold_targets()
            # slow down inside 4*tol so the stop is not overshot by a whole step
            scale = min(1.0, abs(err) / max(4.0 * tol, 1e-9))
            w = np.sign(err) * speed * max(scale, 0.15)
            base_action = np.array([0.0, np.clip(w, -omega_scale, omega_scale) / omega_scale])
            action = self._compose(arm_action, body_action, base_action)
            out = self._step(action)
            if self._stopped_by_horizon("turn_in_place"):
                reason = "horizon"
                break
            if stop_when is not None and stop_when():
                reason = "stop_when"
                break
        self._report("turn_in_place", plan=None, steps=i + 1, reason=reason,
                     goal_yaw=round(goal_yaw, 4), err=round(float(err), 4))
        if i < 0:
            return -1
        return out

    def _plan_base_yaw(self, angle: float) -> dict:
        """The yaw-only path for a turn of `angle`, or a `status` naming the obstacle.

        Timing from the planner's limits for the yaw joint (`joint_vel_limits[2]`,
        `joint_acc_limits[2]` — 0.9 rad/s, 0.9 rad/s² as constructed); rate stored in
        the base controller's normalized channel units. Collision: the current full
        qpos with the yaw substituted, the planning world's robot↔env and self checks
        at `sweep_samples(arc)` poses per candidate arc, with whatever is held drawn
        where physics has it — `HeldBodies` (`base_yaw.py`) both re-syncs the planning
        world from the simulator and undoes mplib 0.2.1's missing base pose; without
        the sync the residual turn below, planned after `follow_rotation` has already
        swung the base, would sweep the arc against a cup metres from the hand.

        Pairs already in contact at the start pose (the held cup grazing a counter, a
        self-touch the SRDF does not list) are subtracted: they are not this turn's
        doing, and left in they would refuse every turn the robot ever asks for.
        """
        planner = self.planner
        world = planner.planning_world
        art = world.get_planned_articulations()[0]
        # Sync first — `HeldBodies` calls `planner.update_from_simulation()` before it
        # reads a single pose (why: its docstring; attachments survive the sync). The
        # base pose is the planning articulation's own: the identity when the world
        # folds the robot's pose into the root joints (K53, `SapienPlanningWorldV2`),
        # in which case HeldBodies' frame correction is a no-op and only its sync
        # matters; mplib's base pose otherwise.
        held = HeldBodies(world, art.get_base_pose(), planner.update_from_simulation)
        qpos = self.robot.get_qpos().cpu().numpy()[0].astype(np.float64)
        yaw_index = list(planner.move_group_joint_indices).index(self.YAW_JOINT_INDEX)

        def pairs_at(offset: float) -> set:
            q = qpos.copy()
            q[self.YAW_JOINT_INDEX] += offset
            art.set_qpos(planner.fold_qpos(q), True)
            held.place()
            pairs = list(world.check_robot_collision()) + list(world.check_self_collision())
            return {f"{c.link_name1}<->{c.link_name2}" for c in pairs}

        def colliding_at(offset: float):
            return new_contacts(pairs_at(offset), baseline)

        try:
            baseline = pairs_at(0.0)  # the robot as it stands: not the turn's doing
            chosen, why = sweep_yaw(angle, colliding_at)
        finally:
            art.set_qpos(planner.fold_qpos(qpos), True)
            held.restore()
        if chosen is None:
            if baseline:
                why += f" (already touching before the turn, ignored: {', '.join(sorted(baseline)[:2])})"
            self._report("rotate_base_z", short_way=round(float(angle), 3), chosen=None, refused=why)
            return {"status": why}

        base_controller = self.env_agent.controller.controllers["base"]
        rate_scale = (
            float(base_controller.config.upper[1]) if base_controller.config.normalize_action else 1.0
        )
        result = yaw_path(
            qpos[planner.move_group_joint_indices],
            yaw_index,
            chosen,
            v_max=float(planner.joint_vel_limits[yaw_index]),
            a_max=float(planner.joint_acc_limits[yaw_index]),
            dt=self.base_env.control_timestep,
            rate_scale=rate_scale,
        )
        result["short_way"] = float(angle)
        self._report(
            "rotate_base_z",
            short_way=round(float(angle), 3),
            chosen=round(float(chosen), 3),
            knots=int(result["position"].shape[0]),
            dur=round(float(result["duration"]), 2),
            held=held.names,
        )
        return result

    def follow_forward_path_w_refinement(
        self, result, refine: bool = False, stop_when=None, body_hold=None
    ):
        self._reset_execution_noise()
        # K55. A plan can come back `Success` with **no knots**: the goal was already
        # satisfied to within the planner's tolerance, so there is nothing to
        # interpolate. `_final_qpos_dict` then indexes `[-1]` into an empty array and
        # the episode dies with `IndexError: index -1 is out of bounds for axis 0
        # with size 0`. Nothing in the shipped staging produced one, because every
        # move it makes has something to do; splitting a move in two (do the torso's
        # share first, then the arm's — `water_plants_planner.TORSO_FIRST`) makes the
        # second half a no-op whenever the first half covered it, which is exactly the
        # case for a torso-only target. Executing nothing is the correct behaviour
        # here, not a crash.
        if np.asarray(result["position"]).shape[0] == 0:
            self._report("follow", plan="empty", exec=0, reached=True)
            return self.idle_steps(t=1)

        qpos_dict_final = self._final_qpos_dict(result)
        n_step = result["position"].shape[0]

        # In `pd_joint_delta_pos` the knot only advances once the arm is within
        # `DELTA_LAG_GATE` of the current one (`_arm_lag`): the delta controller caps the
        # PD error at one step (0.1 rad), so it caps the torque and the speed, and an arm
        # that falls behind an open-loop clock is pulled toward knots AHEAD of it — a
        # straight line in joint space through whatever the plan went around (SeasonDish
        # 3608, 2026-09-09: the approach cut a corner and knocked the shaker 32 cm). The
        # stall re-issues the same knot with the BASE HELD, so the base still integrates
        # exactly the plan's velocities; `DELTA_LAG_MAX_STALL` bounds it per knot.
        gate = self.control_mode in self.COMPOSE_MODES
        i, stalled, stalls_total = 0, 0, 0
        while i < n_step:
            arm_action = (
                self.env_agent.controller.controllers["arm"].qpos[0].cpu().numpy()
            )

            qpos = result["position"][min(i, n_step - 1)]
            qvel = result["velocity"][min(i, n_step - 1)]

            qpos_dict = {}

            for idx, q in zip(self.planner.move_group_joint_indices, qpos):
                joint_name = self.planner.user_joint_names[idx]
                qpos_dict[joint_name] = q

            for n, joint_name in enumerate(
                self.env_agent.controller.controllers["arm"].config.joint_names
            ):
                arm_action[n] = qpos_dict[f"scene-0-{self.robot.name}_{joint_name}"]

            assert self.control_mode in self.COMPOSE_MODES, self.control_mode

            body_action = np.zeros_like(
                self.env_agent.controller.controllers["body"].qpos[0].cpu().numpy()
            )
            body_action[2] = qpos_dict[f"scene-0-{self.robot.name}_torso_lift_joint"]
            if body_hold is not None:
                body_action[:] = body_hold

            base_direction = (
                self.env_agent.base_link.pose.sp.to_transformation_matrix()[:3, 0]
            )
            root_to_world = (
                self.env_agent.robot.root_pose.sp.to_transformation_matrix()[:3, :3]
            )
            base_vel = np.array([qvel[0], qvel[1], 0.0])
            base_vel_wrt_world = root_to_world @ base_vel
            is_forward = np.dot(base_vel_wrt_world, base_direction)
            self._note_lateral(base_vel_wrt_world, is_forward, base_direction)

            base_action = np.array([0.0, 0.0])
            base_action[0] = is_forward

            stall = gate and stalled < self.DELTA_LAG_MAX_STALL and self._arm_lag(arm_action) > self.DELTA_LAG_GATE
            if stall:
                base_action[:] = 0.0
            nominal_arm_action = arm_action.copy()
            arm_action = self._apply_execution_noise(nominal_arm_action)
            action = self._compose(arm_action, body_action, base_action)
            if self.verbose:
                print("arm Action:", np.round(arm_action, 4))
                print("body Action:", np.round(body_action, 4))
                print("base Action:", np.round(base_action, 4))
                print("qpos: ", np.round(self.robot.get_qpos().cpu().numpy()[0], 4))
            obs, reward, terminated, truncated, info = self._step(action)
            if stall:
                stalled += 1
                stalls_total += 1
            else:
                i += 1
                stalled = 0
            if self._stopped_by_horizon("follow_forward_path_w_refinement"):
                break
            if stop_when is not None and stop_when():
                self._report("follow_path", stopped="touch", at=i, of=n_step)
                return obs, reward, terminated, truncated, info
        if stalls_total:
            self._report("follow_path", to_trace=False, knots=n_step, lag_stalls=stalls_total)

        if refine and not self.truncated:
            # REFINEMENT!
            refine_arm_target = nominal_arm_action.copy()
            passed_refine_steps = 0
            last_lift_poses = deque(maxlen=10)
            last_x_base_poses = deque(maxlen=10)
            last_lift_vels = deque(maxlen=10)
            last_x_base_vels = deque(maxlen=10)
            if self.verbose:
                print("==== REFINEMENT ====")

            while not self.check_body_base_close_to_target(qpos_dict_final):
                why = refine_should_stop(
                    passed_refine_steps,
                    self.max_refine_steps,
                    last_lift_poses,
                    last_lift_vels,
                    last_x_base_poses,
                    last_x_base_vels,
                )
                if why == "stuck":
                    print("Robot is stuck")
                    break
                if why == "max":
                    print(f"Reached max refining steps ({self.max_refine_steps})!")
                    break

                body_action = np.zeros_like(
                    self.env_agent.controller.controllers["body"].qpos[0].cpu().numpy()
                )
                body_action[2] = qpos_dict_final[
                    f"scene-0-{self.robot.name}_torso_lift_joint"
                ]
                body_action[0] = body_action[1] = 0.0

                base_action = np.array([0.0, 0.0])

                last_lift_poses.append(
                    self.env_agent.controller.controllers["body"]
                    .qpos[0]
                    .cpu()
                    .numpy()[2]
                )
                last_x_base_poses.append(
                    self.env_agent.controller.controllers["base"]
                    .qpos[0]
                    .cpu()
                    .numpy()[0]
                )

                last_lift_vels.append(
                    self.env_agent.controller.controllers["body"]
                    .qvel[0]
                    .cpu()
                    .numpy()[2]
                )
                last_x_base_vels.append(
                    self.env_agent.controller.controllers["base"]
                    .qvel[0]
                    .cpu()
                    .numpy()[0]
                )

                noisy_arm_target = self._apply_execution_noise(refine_arm_target)
                action = self._compose(noisy_arm_target, body_action, base_action)
                if self.verbose:
                    print("arm Action:", np.round(noisy_arm_target, 4))
                    print("body Action:", np.round(body_action, 4))
                    print("base Action:", np.round(base_action, 4))
                    print("Full: ", np.round(self.robot.get_qpos().cpu().numpy()[0], 4))
                obs, reward, terminated, truncated, info = self._step(action)
                passed_refine_steps += 1
                if self._stopped_by_horizon("refinement"):
                    break

        return obs, reward, terminated, truncated, info
