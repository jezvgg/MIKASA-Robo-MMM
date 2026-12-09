"""The one command line, env builder and verdict for every benchmark planner.

Each planner keeps its own ``solve``/``planning`` and its own motion code; this
module owns everything around them, so the ten entry points behave alike:

* the same flags with the same meaning and the same defaults
  (``--seed`` default 0 everywhere, not 3 in one file, 11 in another, 1000 in a
  third);
* the same env for the same task — the env comes from
  :mod:`utils.task_registry`, and a pinned task builds it from its profile, so
  ``python -m planners.same_drawer_planner --seed 8250000`` and
  ``python scripts/collection_episode.py same_drawer 8250000`` run the same
  simulation (before this module they did not: the planner's own ``__main__``
  passed no motion parameters and no noise);
* the same verdict classification and the same exit codes;
* the same ``log_event``/step-observer host, so the legacy planners no longer
  depend on a ``PlannerLogger`` that only their private ``__main__`` created.

Exit codes::

    0  success          1  missed (ran, task unsolved)
    2  usage (argparse)  3  error (exception during planning)
    4  no_plan (-1 sentinel)   5  truncated at the horizon
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

from utils.task_registry import TASKS, TaskSpec, spec as resolve_spec

EXIT_SUCCESS = 0
EXIT_MISSED = 1
EXIT_USAGE = 2
EXIT_ERROR = 3
EXIT_NO_PLAN = 4
EXIT_TRUNCATED = 5

NOISE_KWARGS = {"waypoint_noise_seed", "waypoint_noise_m", "action_noise",
                "noise_hold", "execution_noise_seed"}

EXIT_CODES = {
    "success": EXIT_SUCCESS,
    "missed": EXIT_MISSED,
    "no_plan": EXIT_NO_PLAN,
    "truncated": EXIT_TRUNCATED,
    "error": EXIT_ERROR,
    "non_replayable": EXIT_ERROR,
}


@dataclass
class BuiltEnv:
    env: object
    profile: dict | None
    assisted_grasp: bool | None
    render_mode: str | None
    base: object


class NullPlannerLogger:
    """`PlannerLogger`'s event/observer host without files.

    The legacy planners call ``env.add_step_observer``, ``env.remove_step_observer``
    and ``env.log_event`` on the env they are handed. Those methods lived on the
    old scene base class; today only `PlannerLogger` provides them, so a planner
    started without ``--log-dir`` died with ``AttributeError`` (measured on
    ``MyRoboCasa_TakeItBack-v1`` and ``MyRoboCasa_FridgeVeggies-v1``, seed 400:
    ``'MyRoboCasaSceneTakeItBack' object has no attribute 'remove_step_observer'``).
    This wrapper is the same protocol, no files: observers run every step,
    events print the way ``collection_episode`` prints them.
    """

    def __init__(self, env):
        self.env = env
        self._step = 0
        #: Steps across resets: a planner that resets at the end (the legacy
        #: `planning()` does) would otherwise report the episode's length as 0.
        self.total_steps = 0
        self._step_observers = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def add_step_observer(self, callback):
        self._step_observers.append(callback)
        return callback

    def remove_step_observer(self, callback):
        self._step_observers.remove(callback)

    # The rest of `PlannerLogger`'s planner-facing API, without files. The legacy
    # planners do not distinguish "logging requested" from "logging available".
    def track_object(self, handle, name):
        return None

    def track_task_actors(self, task, names=None):
        return {}

    def log_motion(self, stage, fn, *args, **kwargs):
        return fn(*args, **kwargs)

    def record_episode_spec(self, spec):
        return None

    def finish(self):
        return None

    def log_event(self, event, message="", **extra):
        import numpy as np

        step = int(np.asarray(self.env.unwrapped.elapsed_steps).reshape(-1)[0])
        tail = " ".join(f"{k}={v}" for k, v in extra.items())
        print(f"[event] step={step} {event} {message} {tail}".rstrip(), flush=True)
        return {"step": step, "event": event, "message": message, **extra}

    def step(self, action):
        self._step += 1
        self.total_steps += 1
        out = self.env.step(action)
        for observer in tuple(self._step_observers):
            observer()
        return out

    def reset(self, *args, **kwargs):
        self._step = 0
        return self.env.reset(*args, **kwargs)

    def close(self):
        return self.env.close()


def add_common_args(parser: argparse.ArgumentParser, spec: TaskSpec) -> argparse.ArgumentParser:
    """The shared flag set. Every planner gets exactly this, via `main`."""
    parser.add_argument("--seed", type=int, default=spec.seed,
                        help=f"episode seed (default {spec.seed} for every planner)")
    parser.add_argument("--scene-idx", type=int, default=None,
                        help="pin the kitchen; omitted keeps the task's default"
                             + (" (this env ignores it)" if not spec.accepts_scene_idx() else ""))
    parser.add_argument("--control-mode", default=None, choices=("pd_joint_pos", "pd_joint_delta_pos"),
                        help="override the task's control mode")
    parser.add_argument("--obs-mode", default=None, choices=("state", "rgb", "rgbd", "sensors"),
                        help="observation mode (default: the task's, state; rgb when recording)")
    parser.add_argument("--sim-backend", default=None, choices=("cpu", "gpu"),
                        help="ManiSkill sim backend (unpinned tasks only; a profile pins it)")
    parser.add_argument("--render-mode", default=None, choices=("rgb_array", "human", "sensors"),
                        help="render mode; rgb_array with --video-dir records a clip")
    parser.add_argument("--video-dir", default=None,
                        help="record one clip here (sets render_mode=rgb_array)")
    parser.add_argument("--no-video", action="store_true",
                        help="disable rendering/recording (with --video-dir this wins)")
    parser.add_argument("--trajectory-out", default=None,
                        help="save every control step's qpos and action to this .npz")
    parser.add_argument("--log-dir", default=None,
                        help="write a PlannerLogger trace (events.jsonl + trajectories) here")
    parser.add_argument("--log-freq", type=int, default=10,
                        help="sim steps between trajectory rows with --log-dir")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="override the env's horizon (registered value by default)")
    parser.add_argument("--assisted-grasp", action=argparse.BooleanOptionalAction, default=None,
                        help="contact-gated grasp assistance; omitted keeps the task/profile default")
    parser.add_argument("--ik-backend", choices=("mplib", "curobo"), default=None,
                        help="IK backend (sets MIKASA_IK_BACKEND)")
    parser.add_argument("--ik-chain", action=argparse.BooleanOptionalAction, default=None,
                        help="solve the contact before its standoff (sets MIKASA_IK_CHAIN)")
    parser.add_argument("--blind", action="store_true",
                        help="memory-free control arm; only for planners that declare blind=")
    parser.add_argument("--debug", action="store_true", help="verbose solver output")
    parser.add_argument("--vis", action="store_true", help="open the debug viewer")
    parser.add_argument("--info", action="store_true", help="print task info after the episode")
    parser.add_argument("--json", action="store_true", help="print the summary as one JSON object")
    parser.add_argument("--list-tasks", action="store_true", help="print the task registry and exit")
    return parser


def _render_mode(args) -> str | None:
    if args.no_video:
        return None
    if args.video_dir:
        return "rgb_array"
    return args.render_mode


def build_env(spec: TaskSpec, args) -> BuiltEnv:
    """Build the task env the way the task's own definition says it must be built.

    Pinned tasks come from their profile (env kwargs and motion parameters): the
    same construction the collection uses, which is what makes a planner run and
    a collection run comparable. Unpinned tasks use the spec's defaults.
    """
    import gymnasium as gym
    import my_scenes  # noqa: F401  registers the envs

    render_mode = _render_mode(args)
    obs_mode = args.obs_mode or ("rgb" if render_mode else spec.obs_mode)
    profile = spec.load_profile()

    def make(**kwargs):
        return gym.make(spec.env_id, num_envs=1, obs_mode=obs_mode,
                        control_mode=kwargs.pop("control_mode", spec.control_mode),
                        robot_uids="ds_fetch", **kwargs)

    if profile is not None:
        from utils.collection.profile import profile_env_kwargs

        kwargs = profile_env_kwargs(profile, obs_mode=obs_mode)
        if render_mode is not None:
            kwargs["render_mode"] = render_mode
        if args.assisted_grasp is not None:
            kwargs["assisted_grasp"] = args.assisted_grasp
        if args.scene_idx is not None:
            if not spec.accepts_scene_idx():
                raise SystemExit(f"{spec.env_id} does not take scene_idx")
            kwargs["scene_idx"] = args.scene_idx
        if args.control_mode and args.control_mode != kwargs.get("control_mode", spec.control_mode):
            raise SystemExit("a pinned profile fixes control_mode; --control-mode would change the task")
        if args.sim_backend and args.sim_backend != kwargs.get("sim_backend"):
            raise SystemExit("a pinned profile fixes sim_backend; use an unpinned task to change it")
        if args.max_steps:
            kwargs["max_episode_steps"] = args.max_steps
        env = gym.make(spec.env_id, **kwargs)
        env.unwrapped.motion_parameters = dict(profile["planner"].get("motion_parameters", {}))
    else:
        # The env's registered default may be the raw-delta mode; every planner here
        # speaks the 13D pd_joint_pos contract unless it says otherwise.
        kwargs = dict(control_mode=args.control_mode or spec.control_mode,
                      render_backend=spec.render_backend, sim_config=dict(spec.sim_config))
        if render_mode is not None:
            kwargs["render_mode"] = render_mode
        if spec.accepts_scene_idx():
            scene_idx = spec.scene_idx if args.scene_idx is None else args.scene_idx
            if scene_idx is not None:
                kwargs["scene_idx"] = scene_idx
        assisted = spec.assisted_grasp if args.assisted_grasp is None else args.assisted_grasp
        if assisted is not None:
            kwargs["assisted_grasp"] = assisted
        if args.sim_backend:
            kwargs["sim_backend"] = args.sim_backend
        if args.max_steps:
            kwargs["max_episode_steps"] = args.max_steps
        env = gym.make(spec.env_id, **kwargs)

    assisted = getattr(env.unwrapped, "assisted_grasp", None)
    return BuiltEnv(env=env, profile=profile, assisted_grasp=assisted,
                    render_mode=render_mode, base=env.unwrapped)


def install_runtime(env, *, name: str, log_dir: str | None, log_freq: int):
    """Wrap the env with the planners' event/observer host (files only with --log-dir)."""
    if log_dir:
        from utils.logging_utils import PlannerLogger

        return PlannerLogger(env, log_dir=log_dir, name=name, log_freq=log_freq)
    return NullPlannerLogger(env)


def _entry(spec: TaskSpec):
    module = spec.load_planner()
    if spec.entry:
        fn = getattr(module, spec.entry)
        return spec.entry, fn
    for name in ("solve", "planning"):
        fn = getattr(module, name, None)
        if callable(fn):
            return name, fn
    raise SystemExit(f"{spec.planner_module} exports neither solve() nor planning()")


def planner_kwargs(spec: TaskSpec, profile: dict | None, seed: int, args) -> dict:
    """The planner call's kwargs, from the same sources the collection uses."""
    # seed always; debug/vis only when asked, because not every legacy planner
    # declares them (veggies: planning(env, seed, debug=False)).
    kwargs = {"seed": seed}
    if args.debug:
        kwargs["debug"] = True
    if args.vis:
        kwargs["vis"] = True
    if profile is not None:
        cfg = profile["planner"]
        if cfg.get("noise_owner") == "planner":
            # A legacy planner seeds and applies its own noise inside planning();
            # the profile pins the env, not a second noise layer.
            pass
        else:
            kwargs.update(
                waypoint_noise_seed=seed + cfg["noise_seed_offset"],
                waypoint_noise_m=cfg["waypoint_noise_m"],
            )
        if cfg.get("noise_owner") != "planner" and "action_noise" in cfg:
            kwargs.update(action_noise=cfg["action_noise"], noise_hold=cfg["noise_hold"],
                          execution_noise_seed=seed + cfg["execution_noise_seed_offset"])
    if args.blind:
        kwargs["blind"] = True
    return kwargs


def call_planner(fn, env, kwargs: dict, *, planner_module: str):
    """Call a planner with only the kwargs its signature declares.

    A kwarg the caller asked for and the planner does not declare is a hard error
    (the ``--blind`` rule from `utils/test_planner`): a silently sighted run, or a
    silently un-noised one, is not the run that was requested.
    """
    parameters = inspect.signature(fn).parameters
    takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if not takes_kwargs:
        # Noise is env-level in a pinned profile, but a legacy planner applies its
        # own (module constants) and does not take these. Dropping a *noise* kwarg
        # is not dropping a user request; dropping --blind would be.
        kwargs = {k: v for k, v in kwargs.items()
                  if k not in NOISE_KWARGS or k in parameters}
    unsupported = [] if takes_kwargs else [k for k in kwargs if k not in parameters]
    if unsupported:
        raise SystemExit(
            f"{planner_module}:{fn.__name__} does not accept {sorted(unsupported)}; "
            "that flag would have been silently dropped"
        )
    if "seed" not in parameters and not takes_kwargs:
        kwargs = {k: v for k, v in kwargs.items() if k in parameters}
    return fn(env, **kwargs)


def trace_steps(env):
    """Record qpos and action of every control step (the .npz written by --trajectory-out)."""
    import numpy as np

    base = env.unwrapped
    trace = {"qpos": [], "action": []}
    original = base.step

    def traced(action):
        out = original(action)
        trace["qpos"].append(np.asarray(base.agent.robot.get_qpos().cpu()).reshape(-1).copy())
        trace["action"].append(np.asarray(action.cpu() if hasattr(action, "cpu") else action,
                                          dtype=np.float32).reshape(-1).copy())
        return out

    base.step = traced
    return trace, lambda: setattr(base, "step", original)


def run(spec: TaskSpec, fn, args) -> dict:
    """One episode under the common contract; returns the summary dict."""
    from utils.mikasa.seeding import seed_everything

    seed_everything(args.seed)
    built = build_env(spec, args)
    env = install_runtime(built.env, name=spec.key, log_dir=args.log_dir, log_freq=args.log_freq)
    record = None
    if args.video_dir and not args.no_video:
        from mani_skill.utils.wrappers.record import RecordEpisode

        record = RecordEpisode(env, args.video_dir, save_trajectory=False, save_video=True,
                               video_fps=20, max_steps_per_video=None)
        env = record
    restore = None
    trace = None
    if args.trajectory_out:
        trace, restore = trace_steps(env)
    verdict, error = "error", None
    try:
        from utils.collection.pipeline import action_only_oracle

        kwargs = planner_kwargs(spec, built.profile, args.seed, args)
        guard = action_only_oracle(env) if spec.pinned else _nullcontext()
        with guard:
            verdict = classify(call_planner(fn, env, kwargs, planner_module=spec.planner_module))
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - reported, not swallowed
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if restore:
            restore()
        steps = int(getattr(env, "total_steps", None)
                    or getattr(built.base, "elapsed_steps", 0))
        if args.info:
            try:
                print(f"[info] task={spec.key} {built.base.get_info()}")
            except Exception:  # noqa: BLE001
                pass
        if record is not None:
            name = f"{spec.key}_seed{args.seed}_{verdict}"
            try:
                env.flush_video(name=name)
                print(f"video {Path(args.video_dir) / (name + '.mp4')}")
            except Exception:  # noqa: BLE001
                pass
        if trace is not None:
            import numpy as np

            np.savez_compressed(args.trajectory_out, qpos=np.asarray(trace["qpos"]),
                                action=np.asarray(trace["action"]), success=verdict == "success",
                                seed=args.seed, task=spec.key)
            print(f"trajectory {args.trajectory_out} steps={len(trace['action'])}")
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass

    if error is not None:
        verdict = "error"
    return {
        "task": spec.key,
        "env_id": spec.env_id,
        "planner": spec.planner_module,
        "seed": args.seed,
        "pinned": spec.pinned,
        "verdict": verdict,
        "success": verdict == "success",
        "steps": steps,
        "error": error,
    }


def _nullcontext():
    import contextlib

    return contextlib.nullcontext()


def classify(result) -> str:
    from utils.test_planner import classify_result

    return classify_result(result)


def summary_line(summary: dict) -> str:
    import json

    fields = dict(task=summary["task"], seed=summary["seed"], pinned=int(summary["pinned"]))
    if summary.get("error"):
        return json.dumps(dict(fields, verdict=summary["verdict"], error=summary["error"]))
    return " ".join(f"{k}={v}" for k, v in dict(
        fields, verdict=summary["verdict"], success=summary["success"], steps=summary["steps"]
    ).items())


def main(spec_: TaskSpec | str, planner=None, argv=None) -> int:
    """Entry point shared by every planner's ``__main__``."""
    spec = resolve_spec(spec_) if isinstance(spec_, str) else spec_
    parser = argparse.ArgumentParser(
        prog=spec.planner_module.replace(".", " / "),
        description=f"{spec.planner_module} on {spec.env_id}"
                    f" ({'pinned profile' if spec.pinned else 'unpinned task'}); "
                    "all planners share this command line — see planners/runner.py",
        epilog=f"task key: {spec.key}" + (f" | collection key: {spec.dataset_key}" if spec.dataset_key else ""),
    )
    add_common_args(parser, spec)
    args = parser.parse_args(argv)
    if args.list_tasks:
        for key, task in TASKS.items():
            print(f"{key:20s} {task.env_id:28s} {task.planner_module:45s} "
                  f"{'pinned' if task.pinned else 'unpinned'}")
        return EXIT_SUCCESS
    if args.ik_backend:
        os.environ["MIKASA_IK_BACKEND"] = args.ik_backend
    if args.ik_chain is not None:
        os.environ["MIKASA_IK_CHAIN"] = "1" if args.ik_chain else "0"
    fn = planner or _entry(spec)[1]
    try:
        summary = run(spec, fn, args)
    except Exception:
        # A crash is not a verdict: exit 1 means the planner ran and missed, so an
        # uncaught traceback must not be able to look like a task failure in a sweep.
        traceback.print_exc()
        print(f"task={spec.key} seed={args.seed} pinned={int(spec.pinned)} verdict=error",
              file=sys.stderr)
        return EXIT_ERROR
    if args.json:
        import json

        print(json.dumps(summary, sort_keys=True))
    else:
        print(summary_line(summary))
    return EXIT_CODES[summary["verdict"]]

