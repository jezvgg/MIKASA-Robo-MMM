"""Compare served policy actions against recorded actions for the same frames.

Run this when a closed-loop rollout scores zero: if the policy reproduces the
demonstration actions on demonstrated states, the checkpoint and the input
contract are fine and the failure lies in execution/horizon; if it does not,
the observation or normalisation contract is broken.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from utils.policies.data import CAMERAS, FetchDataset


def observation(sample):
    images = sample["images"]
    return {
        "observation/image": images[CAMERAS[0]],
        "observation/hand_image": images[CAMERAS[1]],
        "observation/side_image": images[CAMERAS[2]],
        "observation/state": sample["state"],
        "prompt": sample["prompt"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--task", default="takeitback")
    parser.add_argument("--frames", default="0,60,300")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    source = FetchDataset(args.root)
    client = WebsocketClientPolicy(host=args.host, port=args.port)
    print("reset", client.infer({"reset": True}), flush=True)

    episode = next(e for e in source.episodes if e.task == args.task)
    rank = episode.global_index
    start = source.ends[rank - 1] if rank else 0
    for frame in (int(value) for value in args.frames.split(",")):
        sample = source.sample(start + frame, 20)
        reply = client.infer(observation(sample))
        predicted = np.asarray(reply["actions"], dtype=np.float32)
        recorded = sample["actions"]
        width = min(len(predicted), len(recorded))
        error = np.abs(predicted[:width] - recorded[:width])
        print(json.dumps({
            "task": args.task,
            "frame": frame,
            "state": np.round(sample["state"], 3).tolist(),
            "recorded_mean_abs": float(np.abs(recorded).mean()),
            "predicted_mean_abs": float(np.abs(predicted).mean()),
            "recorded_first": np.round(recorded[0], 3).tolist(),
            "predicted_first": np.round(predicted[0], 3).tolist(),
            "mean_abs_error": float(error.mean()),
            "corr": float(np.corrcoef(predicted[:width].ravel(), recorded[:width].ravel())[0, 1]),
        }), flush=True)


if __name__ == "__main__":
    main()
