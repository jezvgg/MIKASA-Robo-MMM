"""Short real Fetch rollouts with explicit memory reset and 10-Hz ingestion."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from utils.collection.contract import ACTION_REPEAT
from utils.policy_contract import OBSERVATION_CAMERAS
from utils.policies.data import CAMERAS, FetchDataset
from utils.policies.robomme import IMAGE_KEYS, IMAGE_NAMES
from utils.task_registry import dataset_keys

# The registry owns the dataset key -> environment id mapping; this module only reads it.
ENVIRONMENTS = {key: spec.env_id for key, spec in dataset_keys().items()}
# Tasks whose scene needs an explicit kitchen: `MikasaSameDrawer-v0` builds a
# four-drawer column, and only some RoboCasa layouts own `stack_1_main_group_4`.
# Leaving the choice to the default pick raises `no fixture matching ...`.
ENV_KWARGS = {"samedrawer": {"scene_idx": 0}}


def video_frame(obs):
    """Side-by-side RGB frame of the three policy cameras (base, hand, base)."""
    import cv2
    frames = []
    for camera in CAMERAS:
        frame = obs["sensor_data"][camera]["rgb"]
        if hasattr(frame, "detach"):
            frame = frame.detach().cpu().numpy()
        frame = np.asarray(frame)
        if frame.ndim == 4:
            frame = frame[0]
        frame = frame[..., :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frames.append(frame)
    height, width = frames[0].shape[:2]
    frames = [cv2.resize(f, (width, height), interpolation=cv2.INTER_NEAREST)
              for f in frames]
    return np.hstack(frames)


class EpisodeVideo:
    """Stream one rollout to mp4; a codec problem must never kill the episode."""

    def __init__(self, path, fps=20):
        self.path = Path(path)
        self.fps = int(fps)
        self.writer = None
        self.frames = 0
        self.failed = None

    def write(self, obs, label=""):
        if self.failed:
            return
        try:
            import cv2
            frame = cv2.cvtColor(video_frame(obs), cv2.COLOR_RGB2BGR)
            if label:
                cv2.putText(frame, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255, 255, 255), 1, cv2.LINE_AA)
            if self.writer is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                self.writer = cv2.VideoWriter(
                    str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                    (width, height))
                if not self.writer.isOpened():
                    raise RuntimeError(f"cannot open video writer {self.path}")
            self.writer.write(frame)
            self.frames += 1
        except Exception as exc:  # noqa: BLE001 - keep the rollout alive
            self.failed = f"{type(exc).__name__}: {exc}"
            print(f"[video] disabled for {self.path}: {self.failed}", flush=True)

    def close(self):
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception:  # noqa: BLE001
                pass
            self.writer = None


def held_out_seeds(root, tasks):
    """Per-task scene seeds the collector reserved and never recorded.

    ``scripts/collect_tray_demos.py`` writes ``validation_seeds.json`` next to the
    ``meta`` folder and guarantees the list is disjoint from the seeds it recorded,
    so a rollout on these seeds is a genuine held-out episode rather than a
    memorised demonstration.
    """
    table = {}
    for task in tasks:
        path = Path(root) / task / "validation_seeds.json"
        if path.is_file():
            seeds = json.loads(path.read_text()).get("seeds") or []
            if seeds:
                table[task] = [int(seed) for seed in seeds]
    return table


def finite_actions(value):
    actions = np.asarray(value, dtype=np.float32)
    if actions.ndim == 3 and actions.shape[0] == 1:
        actions = actions[0]
    if actions.ndim != 2 or actions.shape[1] != 13 or len(actions) == 0:
        raise ValueError(f"expected nonempty (H,13) actions, got {actions.shape}")
    if not np.isfinite(actions).all():
        raise FloatingPointError("non-finite policy actions")
    return actions


class RoboMMEClient:
    def __init__(self, host, port):
        from openpi_client.websocket_client_policy import WebsocketClientPolicy
        self.client = WebsocketClientPolicy(host=host, port=port)
        self.frames = 0

    def reset(self, session):
        # Upstream openpi-client.reset() is a no-op: use the fork's wire command.
        reply = self.client.infer({"reset": True})
        if reply.get("reset_finished") is not True:
            raise RuntimeError(f"server did not confirm real memory reset: {reply}")
        self.frames = 0

    def ingest(self, observation):
        # The fork buffers every camera of the served modality config (`robomme.Inputs`
        # names them); ingesting only the base frame leaves the memory tensors with one
        # stale view and no hand/gripper evidence.
        reply = self.client.infer({
            "add_buffer": True,
            "images": {name: np.asarray(observation[key])[None, None]
                       for name, key in zip(IMAGE_NAMES, IMAGE_KEYS)},
            "state": np.asarray(observation["observation/state"], dtype=np.float32)[None],
        })
        if reply.get("add_buffer_finished") is not True:
            raise RuntimeError("server did not confirm history ingestion")
        self.frames += 1

    def infer(self, observation):
        return finite_actions(self.client.infer(observation)["actions"])


# Mirrors `utils/policies/fetch_n16_config.ACTION_KEYS` (that module imports gr00t, and
# this file runs in the RoboMME environment), in 13-D layout order.
HAMLET_ACTION_GROUPS = ("single_arm", "gripper", "base_motion", "torso", "control_mode")
HAMLET_STATE_SLICES = {"single_arm": slice(0, 7), "gripper": slice(7, 8),
                       "base_motion": slice(8, 11), "torso": slice(11, 12)}
HAMLET_LANGUAGE_KEY = "annotation.human.action.task_description"


def port_open(port, host="127.0.0.1", timeout=3.0):
    import socket

    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


class PolicyServerProcess:
    """Owns the HAMLET policy server so its lifetime matches one evaluation run.

    A zmq REP server that ever skips a reply is unrecoverable, and the upstream
    `run_gr00t_server.py` wedges on the first request on this pod, so the child is
    supervised: it is restarted whenever a query times out.
    """

    def __init__(self, command, port, log_path, ready_timeout=300.0):
        import subprocess

        self.subprocess = subprocess
        self.command, self.port = list(command), port
        self.log_path, self.ready_timeout = Path(log_path), ready_timeout
        self.process = None

    def start(self):
        import time

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "ab") as log:
            self.process = self.subprocess.Popen(
                self.command, stdout=log, stderr=log, stdin=self.subprocess.DEVNULL,
                start_new_session=True)
        deadline = time.time() + self.ready_timeout
        while time.time() < deadline:
            if port_open(self.port):
                return
            if self.process.poll() is not None:
                raise RuntimeError(f"policy server exited: see {self.log_path}")
            time.sleep(2.0)
        raise TimeoutError(f"policy server did not listen within {self.ready_timeout}s")

    def stop(self):
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=30)
        except self.subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=30)

    def restart(self):
        self.stop()
        self.start()


class HamletClient:
    """Client for the HAMLET N1.6 policy server (`mini_policy_server.py`).

    Verified contract: the observation is nested under the modality group names of
    the checkpoint's own config, and the reply is a dict of per-group action
    arrays, not one flat `fetch_action` vector. Native HAMLET memory lives in
    server-side session caches (`session_ids`), so a query carries a single frame
    per camera.
    """

    def __init__(self, host, port, supervisor=None):
        from gr00t.policy.server_client import PolicyClient
        import zmq
        from utils.policies.hamlet_runtime import HAMLET_VIDEO_KEYS

        self.client = PolicyClient(host=host, port=port, timeout_ms=180000)
        self.socket = self.client.socket
        self.video_keys = HAMLET_VIDEO_KEYS
        self.timeouts(zmq)
        self.supervisor = supervisor

    def timeouts(self, zmq):
        self.client.socket.setsockopt(zmq.RCVTIMEO, 180000)
        self.client.socket.setsockopt(zmq.SNDTIMEO, 180000)
        self.client.socket.setsockopt(zmq.LINGER, 0)

    def reset(self, session):
        # No reset RPC: the server clears a session's caches through
        # `reset_memory` on the first query (`gr00t_policy.py:361-445`), and every
        # episode here uses a fresh session id, so nothing leaks between episodes.
        self.session, self.first, self.frames = session, True, 0

    def ingest(self, observation):
        # Native HAMLET caches one observation per policy query (stride 16).
        pass

    def infer(self, observation):
        images = [observation[key] for key in OBSERVATION_CAMERAS]
        state = np.asarray(observation["observation/state"], dtype=np.float32)
        raw = {"video": {name: image[None, None]
                         for name, image in zip(self.video_keys, images)},
               "state": {group: state[index][None, None]
                         for group, index in HAMLET_STATE_SLICES.items()},
               "language": {HAMLET_LANGUAGE_KEY: [[observation["prompt"]]]}}
        try:
            actions, info = self.client.get_action(raw, options={
                "session_ids": [self.session], "reset_memory": [self.first]})
        except Exception as error:
            if self.supervisor is None:
                raise
            print(f"[hamlet] query failed ({type(error).__name__}); restarting policy server",
                  flush=True)
            self.supervisor.restart()
            import zmq
            self.timeouts(zmq)
            actions, info = self.client.get_action(raw, options={
                "session_ids": [self.session], "reset_memory": [True]})
        self.first = False
        self.frames += 1
        missing = [group for group in HAMLET_ACTION_GROUPS if group not in actions]
        if missing:
            raise KeyError(f"server reply lacks action groups {missing}: {sorted(actions)}")
        return finite_actions(np.concatenate(
            [np.asarray(actions[group], dtype=np.float32) for group in HAMLET_ACTION_GROUPS],
            axis=-1))


def evaluate(args):
    import gymnasium as gym
    import my_scenes  # noqa: F401
    from utils.evaluate_openpi import policy_observation, scalar_bool

    if args.backend == "hamlet" and args.execution_horizon != 16:
        raise ValueError("native HAMLET memory_stride=16 requires execution_horizon=16")
    previous = json.loads(args.output.read_text()) if args.output.exists() else None
    if previous is not None and previous.get("backend") != args.backend:
        raise FileExistsError(f"refusing to overwrite rollout evidence: {args.output}")
    if workspace := os.environ.get("POLICY_WORKSPACE"):
        from utils.policies.workspace import contained, require_space
        contained(Path(workspace), args.output)
        require_space(Path(workspace), 2_000_000_000)
    source = FetchDataset(args.root)
    supervisor = None
    if args.backend == "hamlet" and args.model_path:
        command = [args.policy_python, str(args.policy_server), str(args.model_path),
                   str(args.port)]
        supervisor = PolicyServerProcess(command, args.port, args.server_log)
        supervisor.start()
    if args.backend == "hamlet":
        client = HamletClient(args.host, args.port, supervisor)
    else:
        client = RoboMMEClient(args.host, args.port)
    results = []
    completed = set()
    if previous is not None:
        # Resume: a shard killed mid-run keeps every rollout already written.
        results = list(previous.get("rollouts", []))
        completed = {(row["task"], row["seed"]) for row in results}
        print(f"[resume] {len(results)} rollouts already recorded", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reserved = held_out_seeds(args.root, source.tasks)
    selected = [name.strip() for name in args.jobs.split(",") if name.strip()] or list(source.tasks)
    unknown = sorted(set(selected) - set(source.tasks))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    for task in selected:
        prompt = source.instructions[(task, 0)]
        seeds = reserved.get(task, [])
        longest = max(e.length for e in source.episodes if e.task == task)
        limit = int(args.episode_multiplier * longest * 2) if args.episode_multiplier > 0 else args.max_steps
        for episode in range(args.episode_offset, args.episode_offset + args.episodes):
            slot = args.seed_offset + episode
            seed = seeds[slot] if slot < len(seeds) else args.start_seed + slot
            session = f"{args.backend}:{task}:{args.output.stem}:{seed}"
            if (task, seed) in completed:
                continue
            started = time.time()
            recorder = None
            env = gym.make(ENVIRONMENTS[task], num_envs=1, obs_mode="rgb",
                render_mode="rgb_array", control_mode="pd_joint_pos", robot_uids="ds_fetch",
                sim_backend="physx_cpu", render_backend=args.render_backend, assisted_grasp=True,
                max_episode_steps=limit, **ENV_KWARGS.get(task, {}))
            # Every scene registers its own planner-calibrated horizon (depth_recall
            # 5700, season_dish 2000, same_drawer 1600, cabinet_search 9000, takeitback
            # and veggie none), which is exactly the recorded demo length and therefore
            # fires *before* a doubled budget. ManiSkill's TimeLimitWrapper reads the
            # value passed to ``gym.make`` and drops the registered one
            # (mani_skill/utils/registration.py:TimeLimitWrapper.__init__), so the kwarg
            # below is what actually widens the episode.
            effective = getattr(env, "_max_episode_steps", None)
            if effective is not None and int(effective) != limit:
                raise ValueError(
                    f"scene horizon override failed for {task}: wrapper enforces "
                    f"{effective}, requested {limit}")
            try:
                action_space = getattr(env.unwrapped, "single_action_space", env.action_space)
                if tuple(action_space.shape) != (13,):
                    raise ValueError("simulator does not expose the canonical 13D Fetch action")
                if env.unwrapped.control_freq != 20:
                    raise ValueError("ACTION_REPEAT=2 requires 20-Hz simulator control")
                obs, _ = env.reset(seed=seed)
                if args.video_dir:
                    recorder = EpisodeVideo(
                        Path(args.video_dir) / f"{args.output.stem}__{task}__seed{seed}.mp4",
                        fps=args.video_fps)
                    recorder.write(obs, f"{task} seed={seed} step=0")
                client.reset(session)
                client.ingest(policy_observation(obs, prompt))
                step, finished, success, queries = 0, False, False, 0
                last_shape = None
                while step < limit and not finished:
                    actions = client.infer(policy_observation(obs, prompt))
                    queries += 1
                    last_shape = list(actions.shape)
                    for action in actions[:args.execution_horizon]:
                        repeats = 0
                        for _ in range(ACTION_REPEAT):
                            obs, _, terminated, truncated, info = env.step(action)
                            step += 1
                            repeats += 1
                            success |= scalar_bool(info["success"])
                            if recorder is not None:
                                recorder.write(
                                    obs,
                                    f"{task} seed={seed} step={step} q={queries}"
                                    + (" SUCCESS" if success else ""))
                            finished = scalar_bool(terminated) or scalar_bool(truncated) or step >= limit
                            if finished:
                                break
                        if repeats == ACTION_REPEAT:
                            client.ingest(policy_observation(obs, prompt))
                        if finished:
                            break
                result = {"task": task, "env_id": ENVIRONMENTS[task], "seed": seed,
                          "simulator_steps": step, "queries": queries, "last_action_shape": last_shape,
                          "history_observations": client.frames, "session": session,
                          "real_reset_requested": True, "success_once": success,
                          "elapsed_s": round(time.time() - started, 1),
                          "video": str(recorder.path) if recorder and recorder.frames else None,
                          "video_frames": recorder.frames if recorder else 0,
                          "max_steps": limit,
                          "control_hz": 20, "data_hz": 10, "action_repeat": ACTION_REPEAT,
                          "history_stride_data_steps": 16 if args.backend == "hamlet" else 1}
            except Exception as exc:  # one broken episode must not kill a whole shard
                result = {"task": task, "env_id": ENVIRONMENTS[task], "seed": seed,
                          "error": f"{type(exc).__name__}: {exc}", "success_once": False,
                          "elapsed_s": round(time.time() - started, 1),
                          "video": str(recorder.path) if recorder and recorder.frames else None,
                          "video_frames": recorder.frames if recorder else 0,
                          "max_steps": limit, "control_hz": 20, "data_hz": 10,
                          "action_repeat": ACTION_REPEAT, "real_reset_requested": True,
                          "session": session}
            finally:
                if recorder is not None:
                    recorder.close()
                env.close()
            results.append(result)
            args.output.write_text(json.dumps({"backend": args.backend, "rollouts": results}, indent=2))
            print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("robomme", "hamlet"), required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--execution-horizon", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=2, help="per task, allowing cross-episode reset tests")
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--episode-multiplier", type=float, default=0.0,
                        help="per-task step limit as a multiple of the longest recorded episode (2 = twice as long); overrides --max-steps")
    parser.add_argument("--jobs", default="", help="comma separated task subset; default every task")
    parser.add_argument("--model-path", default="", help="checkpoint to serve in-process")
    parser.add_argument("--policy-python", default="", help="interpreter with the gr00t stack")
    parser.add_argument("--policy-server", default="", type=Path, help="mini_policy_server.py")
    parser.add_argument("--server-log", default="", type=Path, help="policy server log file")
    parser.add_argument("--episode-offset", type=int, default=0,
                        help="start at this index into the held-out seed list (resume a partially done task)")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--seed-offset", type=int, default=0,
                        help="index of the first reserved validation seed to use; lets shards split a task's seed list")
    parser.add_argument("--render-backend", default="sapien_cuda")
    parser.add_argument("--video-dir", type=Path, default=None,
                        help="save one mp4 per rollout: the three policy cameras side by side")
    parser.add_argument("--video-fps", type=int, default=20)
    args = parser.parse_args()
    if min(args.execution_horizon, args.episodes, args.max_steps, args.port) <= 0:
        parser.error("horizon, episodes, steps and port must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
