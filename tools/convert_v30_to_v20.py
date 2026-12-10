"""Convert a LeRobot v3.0 dataset (one folder per task) into the v2.0 layout GR00T/HAMLET reads.

Why this exists: our corpus is LeRobot v3.0 (``data/chunk-000/file-000.parquet`` holding many
episodes, ``videos/<camera>/chunk-000/file-000.mp4`` holding ~15 episodes back to back,
``meta/tasks.parquet``, ``meta/episodes/`` directory).  GR00T N1.5 (and therefore HAMLET) only
reads v2.0: one parquet per episode, one mp4 per episode per camera, plus
``meta/tasks.jsonl``, ``meta/episodes.jsonl`` and the GR00T-specific ``meta/modality.json``
(seedocs in ``gr00t/data/dataset.py``: LE_ROBOT_EPISODE_FILENAME, LE_ROBOT_TASKS_FILENAME,
LE_ROBOT_MODALITY_FILENAME).

Videos are re-encoded as all-intra H.264 yuv420p, not just cut.  Two reasons:

* the source is ``yuv444p``, which hardware decoders refuse and which the training stack would
  have to convert anyway;
* GR00T fetches history frames *by timestamp* (``get_frames_by_timestamps``), i.e. it seeks to
  ``t-48, t-32, t-16, t`` inside one mp4.  With a normal GOP each of those four seeks decodes
  from the previous keyframe (up to ~20 frames at 10 Hz), so a sample costs ~80 decoded frames
  instead of 4.  ``keyint=1`` makes every frame a keyframe, which removes that 20x amplification
  at the price of a larger file (small frames: 128x128 and 256x256).

    # whole corpus, one folder per task, written where the trainer can read it fast
    python tools/convert_v30_to_v20.py MIKASA-Robo-MMM/MIKASA-Robo-MMM --out /home/user/hamlet-v20

    # a two-episode check first
    python tools/convert_v30_to_v20.py MIKASA-Robo-MMM/MIKASA-Robo-MMM --out /tmp/probe \
        --tasks takeitback --limit 2

Requires: av, numpy, pyarrow, huggingface_hub (and the HF token that can read the private repo,
usually already in ``~/.cache/huggingface/token``).
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import pathlib
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TASKS = ("cabinetsearch", "depthrecall", "samedrawer", "seasondish", "takeitback", "veggie")

# GR00T modality key -> (source camera column, slice of the action/state vector)
CAMERAS = {
    "image": "observation.images.left_base_camera_link",
    "wrist_image": "observation.images.fetch_hand",
    "side_image": "observation.images.right_base_camera_link",
}
# 13D action / 12D state of ds_fetch, as exported by utils/collection/export_lerobot.py.
STATE_SLICES = {
    "single_arm": (0, 7),
    "gripper": (7, 8),
    "base_motion": (8, 11),
    "torso": (11, 12),
}
ACTION_SLICES = {
    "single_arm": (0, 7),
    "gripper": (7, 8),
    "base_motion": (8, 11),
    "torso": (11, 12),
    "control_mode": (12, 13),
}
DATA_COLUMNS = [
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
]


def modality_json() -> dict:
    return {
        "state": {k: {"start": a, "end": b} for k, (a, b) in STATE_SLICES.items()},
        "action": {k: {"start": a, "end": b} for k, (a, b) in ACTION_SLICES.items()},
        "video": {k: {"original_key": v} for k, v in CAMERAS.items()},
        # GR00T resolves the instruction through meta/tasks.jsonl with this column as the
        # episode/step-local index; the parquet has task_index, not a per-row task string.
        "annotation": {"human.action.task_description": {"original_key": "task_index"}},
    }


def _token() -> str | None:
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:  # huggingface_hub missing or no login - public files still work
        return None


def fetch(source: str, revision: str | None, rel: str, cache: str) -> pathlib.Path:
    """Stream one repo file into a mirrored cache path.

    ``hf_hub_download`` (and its xet transfer) is unusably slow on this NFS mount: measured
    1.0-1.2 MB/s, dominated by lock files and per-chunk metadata. A plain HTTP stream from the
    same CDN reaches 34.5 MB/s on one connection and 206 MB/s with eight in flight, so the
    converter talks to the CDN itself and keeps the ``<cache>/<repo-relative-path>`` layout.
    """
    import requests

    dest = pathlib.Path(cache) / rel
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{source}/resolve/{revision or 'main'}/{rel}"
    token = _token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    part = dest.with_name(dest.name + ".part")
    failure: Exception | None = None
    for _ in range(20):
        have = part.stat().st_size if part.exists() else 0
        request_headers = dict(headers)
        if have:
            request_headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=request_headers, stream=True, timeout=300,
                              allow_redirects=True) as response:
                if response.status_code == 416:
                    part.replace(dest)
                    return dest
                response.raise_for_status()
                mode = "ab" if have and response.status_code == 206 else "wb"
                with open(part, mode) as handle:
                    for chunk in response.iter_content(chunk_size=1 << 22):
                        if chunk:
                            handle.write(chunk)
            part.replace(dest)
            return dest
        except Exception as exc:  # noqa: BLE001 - retried below, raised only after the last try
            failure = exc
    raise SystemExit(f"{rel}: download failed: {failure}")


def episode_table(root: pathlib.Path) -> "pd.DataFrame":
    files = sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))
    if not files:
        raise SystemExit(f"no meta/episodes/*/*.parquet under {root}")
    table = pa.concat_tables([pq.read_table(f) for f in files])
    return table.to_pandas().sort_values("episode_index").reset_index(drop=True)


def video_columns(table, key: str) -> dict[str, str]:
    """v3.0 stores per-video bookkeeping as videos/<key>/<field>; tolerate prefix variants."""
    wanted = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    found = {}
    for field in wanted:
        for column in table.columns:
            if column.endswith(f"/{field}") and key in column:
                found[field] = column
                break
        else:
            raise SystemExit(f"episode table has no '{field}' column for {key}: {list(table.columns)[:12]}")
    return found


def write_mp4(path: pathlib.Path, frames: list[np.ndarray], fps: float, crf: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=int(round(fps)))
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {
            "crf": str(crf),
            "preset": "veryfast",
            "bf": "0",
            "g": "1",
            "x264-params": "keyint=1:min-keyint=1:scenecut=0",
        }
        for image in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def decode_ranges(path: pathlib.Path, ranges: list[tuple[float, float]], fps: float) -> list[list[np.ndarray]]:
    """One sequential pass over the file; frames are dispatched to whichever episode range holds them."""
    half = 0.5 / fps
    buckets: list[list[np.ndarray]] = [[] for _ in ranges]
    lo = min(r[0] for r in ranges)
    hi = max(r[1] for r in ranges)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(max(lo - 1.0, 0) / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            t = frame.time
            if t is None or t < lo - half:
                continue
            if t >= hi - half:
                break
            for index, (start, end) in enumerate(ranges):
                if start - half <= t < end - half:
                    buckets[index].append(frame.to_ndarray(format="rgb24"))
                    break
    return buckets


def convert_video_group(job: dict) -> dict:
    """Decode one source mp4 once and write one all-intra mp4 per episode."""
    path = fetch(job["source"], job["revision"], job["rel"], job["cache"])
    out_dir = pathlib.Path(job["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # Resumable: an episode whose mp4 already exists is skipped, so a pod restart or a crash
    # costs only the group that was in flight instead of the whole task.
    todo = [(int(e), r, int(n)) for e, r, n in zip(job["episodes"], job["ranges"], job["lengths"])
            if not (out_dir / f"episode_{int(e):06d}.mp4").exists()]
    if not todo:
        return {"episodes": 0, "frames": 0, "skipped": len(job["episodes"])}
    buckets = decode_ranges(path, [(float(r[0]), float(r[1])) for _, r, _ in todo], job["fps"])
    for (episode, _, expected), frames in zip(todo, buckets):
        out = out_dir / f"episode_{episode:06d}.mp4"
        if len(frames) != expected:
            return {"error": f"episode {episode}: decoded {len(frames)} frames, table says {expected}"}
        write_mp4(out, frames, job["fps"], job["crf"])
    return {"episodes": len(todo), "frames": sum(len(b) for b in buckets),
            "skipped": len(job["episodes"]) - len(todo)}


def convert_data_group(job: dict) -> dict:
    """Split one multi-episode v3.0 parquet into one parquet per episode."""
    table = pq.read_table(fetch(job["source"], job["revision"], job["rel"], job["cache"]))
    frame = table.to_pandas()
    columns = [c for c in DATA_COLUMNS if c in frame.columns]
    missing = set(DATA_COLUMNS) - set(columns)
    written = 0
    for episode, length in zip(job["episodes"], job["lengths"]):
        if "dataset_from_index" in job and "dataset_to_index" in job:
            rows = frame[(frame["index"] >= job["dataset_from_index"][episode])
                         & (frame["index"] < job["dataset_to_index"][episode])]
        else:
            rows = frame[frame["episode_index"] == episode]
        rows = rows.sort_values("frame_index")
        if len(rows) != length:
            return {"error": f"episode {episode}: {len(rows)} rows, episodes.jsonl would claim {length}"}
        out = pathlib.Path(job["out"]) / f"episode_{episode:06d}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            continue
        pq.write_table(pa.Table.from_pandas(rows[columns].reset_index(drop=True), preserve_index=False), out)
        written += 1
    return {"episodes": written, "dropped_columns": sorted(missing)}


def plan(table, tasks_frame, limit: int | None) -> dict:
    episodes = table if limit is None else table.head(limit)
    lengths = {int(r["episode_index"]): int(r["length"]) for _, r in episodes.iterrows()}
    jobs_video = []
    for key in CAMERAS.values():
        cols = video_columns(episodes, key)
        grouped: dict[tuple[int, int], list] = {}
        for _, row in episodes.iterrows():
            grouped.setdefault((int(row[cols["chunk_index"]]), int(row[cols["file_index"]])), []).append(row)
        for (chunk, file_index), rows in grouped.items():
            jobs_video.append({
                "key": key,
                "chunk": chunk,
                "file": file_index,
                "episodes": [int(r["episode_index"]) for r in rows],
                "ranges": [(float(r[cols["from_timestamp"]]), float(r[cols["to_timestamp"]])) for r in rows],
                "lengths": [lengths[int(r["episode_index"])] for r in rows],
            })
    jobs_data = []
    if "data/chunk_index" in episodes.columns:
        grouped_data: dict[tuple[int, int], list] = {}
        for _, row in episodes.iterrows():
            grouped_data.setdefault((int(row["data/chunk_index"]), int(row["data/file_index"])), []).append(row)
        for (chunk, file_index), rows in grouped_data.items():
            jobs_data.append({
                "chunk": chunk,
                "file": file_index,
                "episodes": [int(r["episode_index"]) for r in rows],
                "lengths": [lengths[int(r["episode_index"])] for r in rows],
                "dataset_from_index": {int(r["episode_index"]): int(r["dataset_from_index"]) for r in rows},
                "dataset_to_index": {int(r["episode_index"]): int(r["dataset_to_index"]) for r in rows},
            })
    return {"episodes": episodes, "lengths": lengths, "jobs_video": jobs_video, "jobs_data": jobs_data,
            "tasks": tasks_frame}


def write_meta(task_root: pathlib.Path, out_root: pathlib.Path, info: dict, table, tasks_frame, limit) -> dict:
    features = {k: v for k, v in info["features"].items() if k in DATA_COLUMNS or v.get("dtype") == "video"}
    episodes = table if limit is None else table.head(limit)
    total_frames = int(episodes["length"].sum())
    v20_info = {
        "codebase_version": "v2.0",
        "robot_type": info.get("robot_type", "ds_fetch"),
        "total_episodes": int(len(episodes)),
        "total_frames": total_frames,
        "total_tasks": int(len(tasks_frame)),
        "total_videos": int(len(episodes) * len(CAMERAS)),
        "total_chunks": int(np.ceil(len(episodes) / 1000)),
        "chunks_size": 1000,
        "fps": float(info["fps"]),
        "splits": {"train": f"0:{int(len(episodes))}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (out_root / "meta").mkdir(parents=True, exist_ok=True)
    (out_root / "meta/info.json").write_text(json.dumps(v20_info, indent=2) + "\n")
    (out_root / "meta/modality.json").write_text(json.dumps(modality_json(), indent=2) + "\n")
    with (out_root / "meta/tasks.jsonl").open("w") as handle:
        for row in tasks_frame.to_dict("records"):
            handle.write(json.dumps({"task_index": int(row["task_index"]), "task": row["task"]}) + "\n")
    # one folder = one task, so every episode carries the single instruction of this task
    instruction = str(tasks_frame.iloc[0]["task"])
    if "tasks" in episodes.columns:
        first = episodes.iloc[0]["tasks"]
        if hasattr(first, "tolist"):
            first = first.tolist()
        if isinstance(first, str) and first.lstrip().startswith("["):
            try:
                first = ast.literal_eval(first)
            except (ValueError, SyntaxError):
                pass
        if isinstance(first, (list, tuple)) and first:
            instruction = str(first[0])
    with (out_root / "meta/episodes.jsonl").open("w") as handle:
        for _, row in episodes.iterrows():
            handle.write(json.dumps({
                "episode_index": int(row["episode_index"]),
                "tasks": [instruction],
                "length": int(row["length"]),
            }) + "\n")
    stats = task_root / "meta/stats.json"
    if stats.exists():
        shutil.copy(stats, out_root / "meta/stats.json")
    return v20_info


def run_task(task: str, args) -> dict:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(args.source, repo_type="dataset", revision=args.revision)
    meta_files = [name for name in files if name.startswith(f"{task}/meta/")]
    if not meta_files:
        raise SystemExit(f"{task}: no meta files in {args.source}")
    task_root = pathlib.Path(args.cache) / task
    for name in meta_files:
        fetch(args.source, args.revision, name, args.cache)
    if not (task_root / "meta/info.json").exists():
        raise SystemExit(f"{task}: meta/info.json missing from the snapshot at {task_root}")
    out_root = pathlib.Path(args.out) / task
    marker = out_root / ".done"
    if marker.exists() and not args.force:
        print(f"[{task}] already converted ({marker}), skipping", flush=True)
        return {"task": task, "skipped": True}
    marker.unlink(missing_ok=True)
    info = json.loads((task_root / "meta/info.json").read_text())
    table = episode_table(task_root)
    tasks_arrow = pq.read_table(task_root / "meta/tasks.parquet")
    columns = tasks_arrow.column_names
    if "task" in columns:
        tasks_frame = tasks_arrow.select(["task_index", "task"]).to_pandas()
    else:
        # v3.0 keeps the instruction in an unnamed pandas index column that to_pandas() would
        # silently turn into the frame index, so read the arrow columns directly.
        spare = [c for c in columns if c != "task_index"]
        if not spare:
            raise SystemExit(f"{task}: meta/tasks.parquet has no instruction column: {columns}")
        tasks_frame = pd.DataFrame({
            "task_index": tasks_arrow.column("task_index").to_pylist(),
            "task": tasks_arrow.column(spare[0]).to_pylist(),
        })
    tasks_frame = tasks_frame.sort_values("task_index").reset_index(drop=True)
    limit = args.limit
    plan_task = plan(table, tasks_frame, limit)
    info_written = write_meta(task_root, out_root, info, table, tasks_frame, limit)
    print(f"[{task}] {info_written['total_episodes']} episodes, {info_written['total_frames']} frames, "
          f"{len(plan_task['jobs_data'])} data files, {len(plan_task['jobs_video'])} video files", flush=True)

    jobs = []
    for job in plan_task["jobs_data"]:
        rel = f"{task}/" + info["data_path"].format(chunk_index=job["chunk"], file_index=job["file"])
        jobs.append(("data", {**job, "rel": rel, "source": args.source, "revision": args.revision,
                              "cache": args.cache, "out": str(out_root / "data/chunk-000")}))
    for job in plan_task["jobs_video"]:
        rel = f"{task}/" + info["video_path"].format(video_key=job["key"], chunk_index=job["chunk"],
                                                     file_index=job["file"])
        jobs.append(("video", {**job, "rel": rel, "source": args.source, "revision": args.revision,
                               "cache": args.cache,
                               "out": str(out_root / "videos/chunk-000" / job["key"]),
                               "fps": info["fps"], "crf": args.crf}))

    videos = sum(len(j[1]["episodes"]) for j in jobs if j[0] == "video")
    print(f"[{task}] {len(jobs)} jobs, {videos} video files to write", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(convert_data_group if kind == "data" else convert_video_group, job): (kind, job)
                   for kind, job in jobs}
        for future in as_completed(futures):
            kind, job = futures[future]
            result = future.result()
            if "error" in result:
                raise SystemExit(f"[{task}] {kind} chunk-{job['chunk']:03d}/file-{job['file']:03d}: {result['error']}")
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"[{task}] {done}/{len(jobs)} jobs (skipped {result.get('skipped', 0)} episodes in this job)",
                      flush=True)
    marker.write_text(json.dumps({"episodes": info_written["total_episodes"],
                                  "frames": info_written["total_frames"]}))
    if not args.keep_cache:
        shutil.rmtree(pathlib.Path(args.cache) / task, ignore_errors=True)
    return {"task": task, "episodes": info_written["total_episodes"], "frames": info_written["total_frames"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", help="Hub dataset id, e.g. MIKASA-Robo-MMM/MIKASA-Robo-MMM")
    parser.add_argument("--out", required=True, help="destination root; one folder per task is created inside")
    parser.add_argument("--cache", default="/tmp/hf-convert-cache", help="HF download cache (use local disk)")
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--revision", default=None)
    parser.add_argument("--workers", type=int, default=16, help="parallel decode/encode processes")
    parser.add_argument("--crf", type=int, default=18, help="x264 crf; all-intra so this is the only size knob")
    parser.add_argument("--limit", type=int, default=None, help="only the first N episodes of each task (probe)")
    parser.add_argument("--force", action="store_true", help="reconvert a task even if its .done marker exists")
    parser.add_argument("--keep-cache", action="store_true", help="keep the downloaded sources of finished tasks")
    args = parser.parse_args()

    report = []
    for task in args.tasks:
        report.append(run_task(task, args))
        print(f"[{task}] DONE", flush=True)
    total = sum(r.get("frames", 0) for r in report)
    print(json.dumps({"tasks": report, "total_frames": total}, indent=2))


if __name__ == "__main__":
    main()
