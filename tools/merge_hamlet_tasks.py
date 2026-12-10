#!/usr/bin/env python3
"""Merge the per-task LeRobot v2.0 exports into one multi-task dataset.

GR00T's finetune entry point accepts a single dataset path, while our corpus is
one LeRobot v2.0 directory per task. Their multi-dataset machinery
(`ShardedMixtureDataset`) would need a custom launcher, so instead we present the
six task directories as one dataset:

* episode indices are renumbered continuously (0..5999) and the chunk index of
  the merged layout is the task index, matching `chunks_size = 1000`;
* parquet files are copied with `task_index` rewritten to the merged task index,
  because the language modality reads `original_key: task_index` from the parquet
  and looks it up in the merged `tasks.jsonl`;
* videos are symlinked, never copied (122 GB);
* `episodes.jsonl`, `tasks.jsonl`, `info.json` and `stats.json` are rebuilt for
  the merged corpus, `modality.json` is copied (it is identical for all tasks).

Run: python tools/merge_hamlet_tasks.py --src ~/hamlet-v20 --out ~/hamlet-v20-all
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq

TASKS = ("cabinetsearch", "depthrecall", "samedrawer", "seasondish", "takeitback", "veggie")
CAMERAS = (
    "observation.images.left_base_camera_link",
    "observation.images.fetch_hand",
    "observation.images.right_base_camera_link",
)
STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def aggregate_stats(stats: list[dict], weights: list[int]) -> dict:
    """Elementwise aggregation of the per-task LeRobot statistics."""
    merged: dict[str, dict[str, list[float]]] = {}
    for key in stats[0]:
        available = [
            stat for stat in STAT_KEYS if all(stat in entry.get(key, {}) for entry in stats)
        ]
        if not available:
            continue
        merged[key] = {}
        for stat in available:
            values = [entry[key][stat] for entry in stats]
            width = len(values[0])
            if stat == "min" or stat == "q01":
                merged[key][stat] = [min(entry[i] for entry in values) for i in range(width)]
            elif stat == "max" or stat == "q99":
                merged[key][stat] = [max(entry[i] for entry in values) for i in range(width)]
            else:
                total = sum(weights)
                mean = [sum(v[i] * w for v, w in zip(values, weights)) / total for i in range(width)]
                if stat == "mean":
                    merged[key][stat] = mean
                else:
                    var = [
                        sum(w * (v[i] - mean[i]) ** 2 for v, w in zip(values, weights)) / total
                        for i in range(width)
                    ]
                    merged[key][stat] = [x**0.5 for x in var]
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=os.path.expanduser("~/hamlet-v20"))
    parser.add_argument("--out", default=os.path.expanduser("~/hamlet-v20-all"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    src = pathlib.Path(args.src).expanduser()
    out = pathlib.Path(args.out).expanduser()
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"{out} already populated; pass --force to rebuild")
    (out / "meta").mkdir(parents=True, exist_ok=True)

    tasks_frame = []
    episodes_out: list[dict] = []
    stats: list[dict] = []
    weights: list[int] = []
    info = json.loads((src / TASKS[0] / "meta" / "info.json").read_text())
    total_frames = 0
    per_chunk = int(info["chunks_size"])

    for task_index, task in enumerate(TASKS):
        task_root = src / task
        task_info = json.loads((task_root / "meta" / "info.json").read_text())
        frames = int(task_info["total_frames"])
        total_frames += frames
        stats.append(json.loads((task_root / "meta" / "stats.json").read_text()))
        weights.append(frames)

        instruction = read_jsonl(task_root / "meta" / "tasks.jsonl")[0]["task"]
        tasks_frame.append({"task_index": task_index, "task": instruction})

        data_dir = out / "data" / f"chunk-{task_index:03d}"
        data_dir.mkdir(parents=True, exist_ok=True)
        video_root = out / "videos" / f"chunk-{task_index:03d}"
        for camera in CAMERAS:
            (video_root / camera).mkdir(parents=True, exist_ok=True)

        episodes = read_jsonl(task_root / "meta" / "episodes.jsonl")
        for episode in episodes:
            local = int(episode["episode_index"])
            global_index = task_index * per_chunk + local
            episodes_out.append(
                {
                    "episode_index": global_index,
                    "tasks": episode["tasks"],
                    "length": int(episode["length"]),
                }
            )

            source_table = pq.read_table(
                task_root / "data" / "chunk-000" / f"episode_{local:06d}.parquet"
            )
            column_index = source_table.column_names.index("task_index")
            field = source_table.schema.field(column_index)
            source_table = source_table.set_column(
                column_index,
                pa.field("task_index", field.type, field.nullable),
                pa.array([task_index] * source_table.num_rows, type=field.type),
            )
            target = data_dir / f"episode_{global_index:06d}.parquet"
            pq.write_table(source_table, target, compression="snappy")

            for camera in CAMERAS:
                link = video_root / camera / f"episode_{global_index:06d}.mp4"
                source = task_root / "videos" / "chunk-000" / camera / f"episode_{local:06d}.mp4"
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(source)
        print(f"{task:15s} merged {len(episodes):5d} episodes, chunk-{task_index:03d}")

    merged_info = dict(info)
    merged_info.update(
        {
            "total_episodes": len(episodes_out),
            "total_frames": total_frames,
            "chunks_size": per_chunk,
            "splits": {"train": f"0:{len(episodes_out)}"},
        }
    )
    (out / "meta" / "info.json").write_text(json.dumps(merged_info, indent=2) + "\n")
    with (out / "meta" / "episodes.jsonl").open("w") as handle:
        for episode in episodes_out:
            handle.write(json.dumps(episode) + "\n")
    with (out / "meta" / "tasks.jsonl").open("w") as handle:
        for entry in tasks_frame:
            handle.write(json.dumps(entry) + "\n")
    (out / "meta" / "stats.json").write_text(
        json.dumps(aggregate_stats(stats, weights), indent=2) + "\n"
    )
    (out / "meta" / "modality.json").write_text(
        (src / TASKS[0] / "meta" / "modality.json").read_text()
    )

    lengths = sum(episode["length"] for episode in episodes_out)
    print(
        f"merged: episodes={len(episodes_out)} frames={total_frames} "
        f"sum(length)={lengths} tasks={len(tasks_frame)} out={out}"
    )


if __name__ == "__main__":
    main()
