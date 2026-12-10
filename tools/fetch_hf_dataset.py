"""Download a public Hugging Face dataset tree over HTTPS (proxy-aware).

Used on gangway where `hf download` is not installed and the mirror proxy only
allows huggingface.co: the Hub JSON API lists siblings, resolve URLs stream bytes.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = sys.argv[1] if len(sys.argv) > 1 else "MIKASA-Robo-MMM/MIKASA-Robo-MMM"
DEST = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/dataset/MIKASA-Robo-MMM")
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
API = f"https://huggingface.co/api/datasets/{REPO}?blobs=true"


def list_files() -> list[tuple[str, int]]:
    with urllib.request.urlopen(API, timeout=120) as response:
        payload = json.load(response)
    files = []
    for sibling in payload["siblings"]:
        name = sibling["rfilename"]
        size = sibling.get("size") or 0
        if name in (".gitattributes",):
            continue
        files.append((name, int(size)))
    return files


def fetch(item: tuple[str, int]) -> tuple[str, int]:
    name, size = item
    target = os.path.join(DEST, name)
    if os.path.exists(target) and (size == 0 or os.path.getsize(target) == size):
        return name, size
    os.makedirs(os.path.dirname(target) or DEST, exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{urllib.parse.quote(name)}"
    tmp = target + ".part"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=600) as response, open(tmp, "wb") as out:
                while chunk := response.read(8 << 20):
                    out.write(chunk)
            if size and os.path.getsize(tmp) != size:
                raise IOError(f"size mismatch {os.path.getsize(tmp)} != {size}")
            os.replace(tmp, target)
            return name, os.path.getsize(target)
        except Exception as error:  # noqa: BLE001 - retried below
            if attempt == 3:
                print(f"FAILED {name}: {error}", flush=True)
                return name, -1
    return name, -1


def main() -> None:
    files = [item for item in list_files() if item[1] > 0]
    total = sum(size for _, size in files)
    os.makedirs(DEST, exist_ok=True)
    print(f"files={len(files)} bytes={total} ({total / 1e9:.1f} GB)", flush=True)
    state = {"bytes": 0, "files": 0, "failed": 0}
    lock = threading.Lock()

    def run(item):
        name, size = fetch(item)
        with lock:
            if size < 0:
                state["failed"] += 1
            else:
                state["bytes"] += size
                state["files"] += 1
            if state["files"] % 50 == 0:
                print(
                    f"[{state['bytes'] / 1e9:.1f}/{total / 1e9:.1f} GB] files={state['files']}/{len(files)} "
                    f"failed={state['failed']} last={name}",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(run, files))
    print(f"DONE files={state['files']} failed={state['failed']} bytes={state['bytes']}", flush=True)


if __name__ == "__main__":
    main()
