"""One episode of a collection task exactly as the collection runs it, minus the h5.

    PYTHONPATH=. python scripts/collection_episode.py season_dish 20000 [--assisted-grasp]
    PYTHONPATH=. python scripts/collection_episode.py season_dish 7762000 --actions actions.npy

The env comes from the task's pinned profile (`utils/collection/<task>_profile.json`: its
env kwargs, motion parameters, waypoint and execution noise) via the same
`planners.runner.build_env` the planners' own command lines use, and the planner is called
by `utils/collection/pipeline.run_oracle` — the same call `collect_one` makes — under the
same robot-state guard.

``--actions FILE.npy`` replays a recorded episode instead of planning: the file holds an
episode's 10 Hz absolute targets (the LeRobot ``action`` column of our published datasets,
frame order), every target is held for two 20 Hz control steps by
`utils.collection.client.execute_actions`, and with the weld rule off the recorded outcome
must come back.

``--video-dir DIR`` records the render camera to DIR (RecordEpisode,
``render_mode="rgb_array"``); the actions are the same, only frames are kept.
``--trajectory-out`` saves every control step's robot qpos and action to an ``.npz``.
"""
import argparse
import os
import sys
from pathlib import Path

from planners.runner import EXIT_CODES, build_env, install_runtime, trace_steps
from utils.task_registry import pinned, spec as task_spec


def _parse(argv: list[str] | None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=tuple(pinned()))
    parser.add_argument("seed", type=int)
    parser.add_argument("--actions", type=Path, default=None,
                        help="replay this .npy of 10 Hz action targets instead of planning")
    parser.add_argument("--assisted-grasp", action=argparse.BooleanOptionalAction, default=None,
                        help="override the profile's assisted_grasp (a profile without the key is the friction grasp)")
    parser.add_argument("--ik-backend", choices=("mplib", "curobo"), default=None,
                        help="IK from mplib alone, or proposals from cuRobo (robots/fetch/IK_BACKENDS.md)")
    parser.add_argument("--ik-chain", action=argparse.BooleanOptionalAction, default=None,
                        help="solve the contact before its standoff (planners/oracle/ik_chain.py)")
    parser.add_argument("--video-dir", default=None, help="record the render camera's clip here")
    parser.add_argument("--trajectory-out", default=None,
                        help="save every control step's robot qpos and action to this .npz")
    args = parser.parse_args(argv)
    # The fields `planners.runner.build_env` reads, at their "nothing overridden" values.
    args.render_mode = "rgb_array" if args.video_dir else None
    args.no_video = False
    args.obs_mode = None
    args.scene_idx = None
    args.control_mode = None
    args.sim_backend = None
    args.max_steps = 0
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    spec = task_spec(args.task)

    from utils.collection.pipeline import run_oracle
    from utils.mikasa.seeding import seed_everything

    seed = args.seed
    seed_everything(seed)
    built = build_env(spec, args)
    profile = built.profile
    env = install_runtime(built.env, name=args.task, log_dir=None, log_freq=0)
    base = env.unwrapped
    assisted_grasp = built.assisted_grasp
    if args.video_dir:
        from mani_skill.utils.wrappers.record import RecordEpisode

        env = RecordEpisode(env, args.video_dir, save_trajectory=False, save_video=True,
                            video_fps=20, max_steps_per_video=None)
    trace, restore_trace = trace_steps(env) if args.trajectory_out else (None, None)
    verdict = None
    steps = 0
    try:
        if args.actions is not None:
            import numpy as np

            from utils.collection.client import execute_actions
            from utils.collection.contract import ACTION_REPEAT

            actions = np.load(args.actions).astype(np.float32)
            seed_everything(seed)
            env.reset(seed=seed)
            result = execute_actions(env, actions, repeat=ACTION_REPEAT)
            info = result["info"]
            flag = lambda k: bool(np.asarray(info[k].cpu() if hasattr(info[k], "cpu") else info[k]).reshape(-1)[0]) \
                if k in info else None
            success = flag("success")
            steps = result["control_steps"]
            print(f"replay task={args.task} seed={seed} assisted_grasp={assisted_grasp} "
                  f"status={result['status']} success={success} success_once={flag('success_once')} "
                  f"steps={steps} of={len(actions) * ACTION_REPEAT}", flush=True)
            verdict = result["status"]
        else:
            verdict = run_oracle(env, profile, seed)
            info = base.get_info()
            success = verdict == "success" and bool(info["success"].reshape(-1)[0])
            steps = int(base.elapsed_steps.reshape(-1)[0])
            print(f"collection_episode task={args.task} seed={seed} assisted_grasp={assisted_grasp} "
                  f"ik_backend={args.ik_backend or 'mplib'} ik_chain={os.environ.get('MIKASA_IK_CHAIN', '0')} "
                  f"verdict={verdict} success={success} steps={steps}", flush=True)
            if (args.ik_backend or "mplib") == "curobo":
                from robots.fetch import curobo_client

                print(f"curobo calls={curobo_client.STATS['calls']} "
                      f"server_ms={curobo_client.STATS['server_ms']:.0f}", flush=True)
        ag = base._ag
        if ag is not None:
            kinds = [k for _, k, _ in ag.events]
            print(f"assisted_grasp establish={kinds.count('establish')} release={kinds.count('release')} "
                  f"events={ag.events}", flush=True)
        if args.trajectory_out:
            import numpy as np

            np.savez_compressed(args.trajectory_out, qpos=np.asarray(trace["qpos"]),
                                action=np.asarray(trace["action"]), success=success, seed=seed,
                                ik_chain=os.environ.get("MIKASA_IK_CHAIN", "0"),
                                joints=np.array([j.name for j in base.agent.robot.get_active_joints()]))
            print(f"trajectory {args.trajectory_out} steps={steps}", flush=True)
        if args.video_dir:
            arm = "chain" if os.environ.get("MIKASA_IK_CHAIN", "0") == "1" else "base"
            name = f"{args.task}_seed{seed}_{arm}{'_ag' if assisted_grasp else ''}_{verdict}"
            env.flush_video(name=name)
            print(f"video {args.video_dir}/{name}.mp4", flush=True)
    finally:
        if restore_trace:
            restore_trace()
        env.close()
    return EXIT_CODES.get(verdict, EXIT_CODES["missed"])


if __name__ == "__main__":
    raise SystemExit(main())
