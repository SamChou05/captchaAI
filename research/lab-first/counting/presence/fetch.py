"""Retrieve original image bytes; verify each against its public GCS ETag."""

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

session = threading.local()
root = Path("images")


def get(v):
    path = root / (v["md5"] + ".png")
    if (
        path.exists()
        and path.stat().st_size == v["size"]
        and hashlib.md5(path.read_bytes()).hexdigest() == v["md5"]
    ):
        return
    if not hasattr(session, "http"):
        session.http = requests.Session()
    for i in range(6):
        try:
            blob = session.http.get(
                "https://storage.googleapis.com/geckonum_t2i_benchmark/" + v["path"],
                timeout=70,
            )
            blob.raise_for_status()
            assert (
                len(blob.content) == v["size"]
                and hashlib.md5(blob.content).hexdigest() == v["md5"]
            )
            tmp = path.with_suffix(".temp")
            tmp.write_bytes(blob.content)
            tmp.replace(path)
            return
        except Exception:
            if i == 5:
                raise
            time.sleep(0.4 * (i + 1))


def main(model):
    root.mkdir(exist_ok=True)
    with open(model + "_manifest.jsonl") as f:
        rows = list(map(json.loads, f))
    rows = list({r["md5"]: r for r in rows}.values())
    with ThreadPoolExecutor(12) as pool:
        for i, _ in enumerate(pool.map(get, rows)):
            if i % 30 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
