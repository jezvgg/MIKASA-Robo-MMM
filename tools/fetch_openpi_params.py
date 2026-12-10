"""Download the public openpi-assets orbax params tree over HTTPS (proxy-aware).

Used on gangway because gs:// needs no SDK: the GCS JSON API lists objects and
media URLs serve them anonymously.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BUCKET = "openpi-assets"
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/pi05_base/params/"
DEST = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/models/pi05_base/params")
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 4


def list_objects() -> list[dict]:
    base = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
    items, token = [], None
    while True:
        url = f"{base}?prefix={urllib.parse.quote(PREFIX)}&maxResults=1000"
        if token:
            url += f"&pageToken={urllib.parse.quote(token)}"
        with urllib.request.urlopen(url, timeout=120) as response:
            page = json.load(response)
        items.extend(page.get("items", []))
        token = page.get("nextPageToken")
        if not token:
            return items


def fetch(item: dict) -> tuple[str, int]:
    name = item["name"]
    size = int(item.get("size", "0"))
    relative = name[len(PREFIX):]
    target = os.path.join(DEST, relative)
    if os.path.exists(target) and os.path.getsize(target) == size:
        return relative, size
    os.makedirs(os.path.dirname(target) or DEST, exist_ok=True)
    url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(name)}"
    tmp = target + ".part"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=300) as response, open(tmp, "wb") as out:
                while chunk := response.read(8 << 20):
                    out.write(chunk)
            if os.path.getsize(tmp) != size:
                raise IOError(f"size mismatch {os.path.getsize(tmp)} != {size}")
            os.replace(tmp, target)
            return relative, size
        except Exception as error:  # noqa: BLE001 - retried below
            if attempt == 2:
                raise
            print(f"retry {relative}: {error}", flush=True)
    return relative, size


def main() -> None:
    items = [item for item in list_objects() if int(item.get("size", "0")) > 0]
    total = sum(int(item["size"]) for item in items)
    os.makedirs(DEST, exist_ok=True)
    print(f"objects={len(items)} bytes={total}", flush=True)
    done = {"bytes": 0}
    lock = threading.Lock()

    def run(item):
        name, size = fetch(item)
        with lock:
            done["bytes"] += size
            print(f"[{done['bytes'] / 1e9:.2f}/{total / 1e9:.2f} GB] {name}", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(run, items))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
