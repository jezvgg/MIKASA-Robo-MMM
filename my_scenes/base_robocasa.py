"""Shared base for the RoboCasa kitchen scenes.

`DsFetchScene` holds the three ds_fetch conventions every kitchen scene here
relies on; `BaseRoboCasaScene` owns the kitchen build, the Fetch start at the
parking pose and the counter-top helpers, and `BaseRoboCasaSimple` derives the
usable counter area and the free floor spawn.
"""

import numpy as np
import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.scene_builder.robocasa.scene_builder import RoboCasaSceneBuilder
from mani_skill.utils.structs import Pose
from utils.robocasa_utils import parking_pose
from utils.scene_utils import degree_to_quanterion, exempt_ds_fetch_from_kitchen, subtract_rect


class DsFetchScene:
    """Mixin for a kitchen task env driven by the project's `ds_fetch` agent.

    Put it before `BaseEnv` in the bases. It holds the camera, start-pose and
    collision-filter conventions that would otherwise be copy-pasted into every
    scene file.
    """

    @property
    def _default_sensor_configs(self):
        """No policy cameras: the VLA contract owns the three reference cameras
        (left/right base link and hand) and nothing else may be rendered."""
        return []

    def _load_agent(self, options: dict):
        # Parking pose until an episode places the robot; see utils.robocasa_utils.
        super()._load_agent(options, parking_pose(self))

    def _fix_ds_fetch_collision_bits(self) -> None:
        """Let the wheels pass through kitchen fixtures, as RoboCasa's own Fetch
        does (`scene_builder` matches the literal uid "fetch", not "ds_fetch")."""
        exempt_ds_fetch_from_kitchen(self.agent, self.robot_uids, scope="wheels")


class BaseRoboCasaScene(DsFetchScene, BaseEnv):
    """RoboCasa kitchen with a ds_fetch robot and a sparse success reward."""

    SUPPORTED_ROBOTS = ["ds_fetch"]
    SUPPORTED_REWARD_MODES = ["sparse", "none"]
    FIXTURE_SEED: int | None = None

    fixture_placements: dict[str, dict[str, object]]
    counter_pos: np.ndarray
    counter_size: np.ndarray

    def __init__(self, robot_uids="ds_fetch", *args, **kwargs):
        super().__init__(robot_uids=robot_uids, *args, **kwargs)
        self.fixture_placements = {}

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        if self.FIXTURE_SEED is not None:
            self._set_episode_rng(self.FIXTURE_SEED, torch.arange(self.num_envs, device=self.device))
        self.scene_builder = RoboCasaSceneBuilder(self)
        self.scene_builder.build()
        self._fix_ds_fetch_collision_bits()
        self.fixture_placements = {
            config["name"]
            + "_"
            + getattr(
                getattr(config["model"], "__class__", None), "__name__", "Wrong"
            ): {
                "pos": getattr(config["model"], "pos", None),
                "quat": getattr(config["model"], "quat", None),
                "size": getattr(config["model"], "size", None),
            }
            for config in self.scene_builder.scene_data[0].get("fixture_cfgs")
        }

        self.counter_pos = self.fixture_placements["counter_main_main_group_Counter"][
            "pos"
        ]
        self.counter_size = self.fixture_placements["counter_main_main_group_Counter"][
            "size"
        ]

    def _counter_top(self) -> float:
        """World z of the main counter's work surface."""
        return self.counter_pos[2] + self.counter_size[2] / 2


class BaseRoboCasaSimple(BaseRoboCasaScene):
    """RoboCasa kitchen base with a computed usable area on the main counter and
    free robot placement on the floor.

    Usable area: the main counter top inset from the edges (EDGE_INSET), minus
    the footprints of fixtures occupying the counter surface (e.g. the sink set
    flush into the counter, counter accessories standing on it). Fixtures are
    detected generically from fixture_placements: any fixture whose vertical
    span reaches the counter top plane and whose footprint overlaps the counter
    is subtracted. Results: self.usable_regions (N, 4) rects [x0, x1, y0, y1]
    at counter top height and self.usable_area (m^2).

    Free placement: the robot is spawned at a random free floor spot, computed
    once at load time as the floor area minus every fixture/object footprint
    (collision AABBs, so rotated fixture groups are handled), inflated by
    ROBOT_RADIUS + FIXTURE_MARGIN. The spawn is re-sampled every episode with a
    random yaw. Candidates: self.free_cells (N, 2), self.floor_bounds.
    """

    FIXTURE_SEED = 102

    # usable area
    EDGE_INSET = 0.08  # inset of the usable area from the counter edges (m)
    BLOCKER_GAP = 0.03  # extra margin around fixtures blocking the counter (m)
    Z_TOL = 0.02  # z tolerance for a fixture to occupy the counter top plane (m)
    MIN_OVERLAP = 0.005  # min x/y overlap with the counter to be a blocker (m)

    # counter-top object placement
    MAX_SAMPLE_ATTEMPTS = 500

    # free placement
    ROBOT_RADIUS = 0.35  # fetch base ~0.54 m wide -> half-width + slack
    FIXTURE_MARGIN = 0.15  # min distance between robot base edge and fixtures
    GRID_CELL = 0.1  # free-space grid resolution

    usable_regions: np.ndarray
    usable_area: float
    free_cells: np.ndarray  # [N, 2] candidate robot (x, y) positions on the floor
    floor_bounds: np.ndarray  # [x0, x1, y0, y1] of the floor in world coords
    agent_pose: sapien.Pose

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        # NOTE: fixture_placements is cleared after __init__ (see BaseRoboCasaScene),
        # so everything derived from it must be captured here.
        self.usable_regions = self._compute_usable_regions()
        self.usable_area = float(
            sum((r[1] - r[0]) * (r[3] - r[2]) for r in self.usable_regions)
        )
        self.free_cells = self._compute_free_cells()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        # Restores the kitchen fixtures (and, for uid "fetch", the robot) first;
        # the spawn below then overwrites the robot pose.
        self.scene_builder.initialize(env_idx)
        pos = self.free_cells[self._main_rng.randint(len(self.free_cells))]
        agent_pos = self.agent.robot.pose.p[0]
        agent_pos[0] = pos[0]
        agent_pos[1] = pos[1]
        q = degree_to_quanterion(z=int(self._sample_spawn_yaw(pos)))
        self.agent_pose = Pose.create_from_pq(p=agent_pos, q=q)
        self.agent.robot.set_pose(self.agent_pose)

    def _sample_spawn_yaw(self, pos):
        """Sample a spawn yaw so the straight arm's gripper (1.13 m forward)
        spawns over the OPEN FLOOR, south of the counter - a random yaw can
        aim the arm over the counter and the gripper spawns INSIDE the
        fixtures (a stuck initial pose; verified: seeds 9/17 - the gripper
        against the oven door / over the stove, failing every drive)."""
        x0, y0 = pos
        r = 1.13
        fb = self.floor_bounds
        front = self.counter_pos[1] - self.counter_size[1] / 2 - 0.10
        cand = np.arange(0, 360, 2)
        tx = x0 + r * np.cos(np.deg2rad(cand))
        ty = y0 + r * np.sin(np.deg2rad(cand))
        ok = (
            (tx >= fb[0] + 0.10) & (tx <= fb[1] - 0.10)
            & (ty >= fb[2] + 0.10) & (ty <= front - 0.05)
        )
        feasible = cand[ok]
        # draw the SAME uniform(0,360) the old code did FIRST - this keeps
        # the RNG stream (and every seed's object layout) identical to the
        # pre-fix runs; the draw is then remapped into the feasible arc
        # deterministically
        u = float(self._main_rng.uniform(0, 360))
        if len(feasible):
            idx = min(int((u / 360.0) * len(feasible)), len(feasible) - 1)
            return int(feasible[idx])
        return int(u)

    # ------------------------------------------------------------------ #
    # Object placement on the counter top
    # ------------------------------------------------------------------ #

    @staticmethod
    def sample_in_rects(rects, rng, half):
        """Uniform [x, y] in a random rect (area-weighted) that fits half extents."""
        if rects is None:
            return None
        ok = [
            r
            for r in rects
            if r[1] - r[0] >= 2 * half[0] and r[3] - r[2] >= 2 * half[1]
        ]
        if not ok:
            return None
        areas = np.array([(r[1] - r[0]) * (r[3] - r[2]) for r in ok])
        r = ok[rng.choice(len(ok), p=areas / areas.sum())]
        return np.array(
            [
                rng.uniform(r[0] + half[0], r[1] - half[0]),
                rng.uniform(r[2] + half[1], r[3] - half[1]),
            ]
        )

    def _sample_separated(self, rng, half_a, half_b, min_dist=0.35):
        """Fallback when a zone is too small: sample both in the whole usable
        area, keeping them at least min_dist apart (different spots)."""
        a = b = None
        for _ in range(200):
            a = self.sample_in_rects(self.usable_regions, rng, half_a)
            b = self.sample_in_rects(self.usable_regions, rng, half_b)
            if a is not None and b is not None and np.linalg.norm(a - b) >= min_dist:
                return a, b
        if a is None or b is None:
            raise RuntimeError("Usable counter area too small for the requested objects")
        return a, b

    def _sample_separated_many(self, rng, halves, rects=None) -> list[np.ndarray]:
        """One random [x, y] spot per object in the given rects (default: the
        usable counter regions).

        A thin strip (h ~0.04 m) cannot take free y sampling, so y is pinned to
        the strip's south band (clear of the counter edge and the cabinet
        overhang) and only x is sampled. Each object gets its own rect when one
        fits; objects sharing a rect are retried with pairwise separation by
        their inflated radii."""
        if rects is None:
            rects = self.usable_regions
        radii = [float(np.linalg.norm(h[:2])) for h in halves]
        order = sorted(range(len(halves)), key=lambda k: -radii[k])
        placed: list[tuple[int, int, np.ndarray]] = []  # (rect idx, object idx, xy)
        for k in order:
            h = halves[k]
            fit = [i for i, r in enumerate(rects) if r[1] - r[0] >= 2 * h[0]]
            if not fit:
                raise RuntimeError(f"Object {k} does not fit any counter region")
            free = [i for i in fit if all(ri != i for ri, _, _ in placed)]
            cand = free if free else fit
            spot = None
            for _ in range(self.MAX_SAMPLE_ATTEMPTS):
                i = cand[rng.randint(len(cand))]
                r = rects[i]
                # y: a released round object ROLLS north ~5-8 cm and the
                # strip's north edge is only a few cm from the cabinet
                # overhang, where the arm cannot reach; sample the south part.
                # The last object (the kinematic container) does not roll, but
                # its AABB with a long handle is taller than the strip, so its
                # ORIGIN is pinned without the AABB margin.
                is_last = k == len(halves) - 1
                y_lo = r[2] if is_last else r[2] + h[1]
                y_hi = r[2] + (r[3] - r[2]) * 0.4
                c = np.array([
                    rng.uniform(r[0] + h[0], r[1] - h[0]),
                    rng.uniform(y_lo, max(y_hi, y_lo + 0.005)),
                ])
                if all(
                    np.linalg.norm(c - s) >= radii[k] + radii[j]
                    for ri, j, s in placed
                    if ri == i
                ):
                    spot = (i, c)
                    break
            if spot is None:
                raise RuntimeError("Could not place all objects on the counter")
            placed.append((spot[0], k, spot[1]))
        return [s for _, _, s in sorted(placed, key=lambda p: p[1])]

    # ------------------------------------------------------------------ #
    # Usable area on the main counter
    # ------------------------------------------------------------------ #

    def _compute_usable_regions(self) -> np.ndarray:
        """Main counter top inset by EDGE_INSET, minus blocking fixtures."""
        cx, cy = self.counter_pos[:2]
        sx, sy = self.counter_size[:2]
        i = self.EDGE_INSET
        regions = [
            np.array(
                [cx - sx / 2 + i, cx + sx / 2 - i, cy - sy / 2 + i, cy + sy / 2 - i]
            )
        ]
        for b in self._counter_blockers():
            gap = self.BLOCKER_GAP
            blocker = np.array([b[0] - gap, b[1] + gap, b[2] - gap, b[3] + gap])
            regions = subtract_rect(regions, blocker)
        return np.asarray(regions)

    def _counter_blockers(self) -> list[np.ndarray]:
        """XY rects (clipped to the counter) of fixtures occupying the counter top."""
        c_pos, c_size = self.counter_pos, self.counter_size
        top_z = self._counter_top()
        x0, x1 = c_pos[0] - c_size[0] / 2, c_pos[0] + c_size[0] / 2
        y0, y1 = c_pos[1] - c_size[1] / 2, c_pos[1] + c_size[1] / 2
        blockers = []
        for name, fp in self.fixture_placements.items():
            if name.endswith("_Counter"):
                continue  # other counters are edge-aligned, never on the top
            pos, size = fp["pos"], fp["size"]
            if pos is None or size is None:
                continue
            pos = np.asarray(pos, dtype=float)
            size = np.asarray(size, dtype=float)
            # vertical span must reach the counter top plane: the sink is flush
            # with the surface, accessories stand on it
            if not (
                pos[2] - size[2] / 2 - self.Z_TOL
                <= top_z
                <= pos[2] + size[2] / 2 + self.Z_TOL
            ):
                continue
            fx0, fx1 = pos[0] - size[0] / 2, pos[0] + size[0] / 2
            fy0, fy1 = pos[1] - size[1] / 2, pos[1] + size[1] / 2
            ox0, ox1 = max(x0, fx0), min(x1, fx1)
            oy0, oy1 = max(y0, fy0), min(y1, fy1)
            if ox1 - ox0 > self.MIN_OVERLAP and oy1 - oy0 > self.MIN_OVERLAP:
                blockers.append(np.array([ox0, ox1, oy0, oy1]))
        return blockers

    # ------------------------------------------------------------------ #
    # Free robot placement on the floor
    # ------------------------------------------------------------------ #

    @staticmethod
    def _body_aabbs(body):
        """World AABB [lower, upper] of an Actor or Articulation, merged over all bodies.
        Returns None if the body has no collision shapes (visual-only, cannot collide)."""
        if hasattr(body, "links"):
            bodies = [b for link in body.links for b in link._bodies]
        else:
            bodies = body._bodies
        aabbs = []
        for b in bodies:
            if not b.get_collision_shapes():
                continue
            aabbs.append(b.get_global_aabb_fast())
        if not aabbs:
            return None
        aabbs = np.array(aabbs)  # [n, 2, 3]
        return aabbs[:, 0].min(axis=0), aabbs[:, 1].max(axis=0)

    def _compute_free_cells(self) -> np.ndarray:
        floor_cfg = next(
            cfg
            for name, cfg in self.fixture_placements.items()
            if name.endswith("_Floor") and "backing" not in name
        )
        fpos, fsize = np.asarray(floor_cfg["pos"]), np.asarray(floor_cfg["size"])
        self.floor_bounds = np.array(
            [
                fpos[0] - fsize[0] / 2,
                fpos[0] + fsize[0] / 2,
                fpos[1] - fsize[1] / 2,
                fpos[1] + fsize[1] / 2,
            ]
        )
        xs = np.arange(
            self.floor_bounds[0] + self.ROBOT_RADIUS,
            self.floor_bounds[1] - self.ROBOT_RADIUS,
            self.GRID_CELL,
        )
        ys = np.arange(
            self.floor_bounds[2] + self.ROBOT_RADIUS,
            self.floor_bounds[3] - self.ROBOT_RADIUS,
            self.GRID_CELL,
        )
        occupied = np.zeros((len(xs), len(ys)), dtype=bool)
        inflate = self.ROBOT_RADIUS + self.FIXTURE_MARGIN
        for name, body in {**self.scene.actors, **self.scene.articulations}.items():
            if name.startswith("floor") or body is self.agent.robot:
                continue
            aabb = self._body_aabbs(body)
            if aabb is None:
                continue
            lower, upper = aabb
            mask = (
                (xs >= lower[0] - inflate) & (xs <= upper[0] + inflate)
            )[:, None] & (
                (ys >= lower[1] - inflate) & (ys <= upper[1] + inflate)
            )[None, :]
            occupied |= mask
        cells = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)[~occupied]
        if len(cells) == 0:
            raise RuntimeError(
                f"No free floor spot for the robot in {self.__class__.__name__}"
            )
        return cells
