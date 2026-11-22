"""Download the original public EgoContact explorer assets for this fixed subset."""

import gzip
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
EVENTS = ROOT / "events.jsonl"
BASE = "https://egocontact.github.io/data/explorer/"
local = threading.local()


def events():
    return [json.loads(s) for s in EVENTS.read_text().splitlines()]


def path(rel):
    return CACHE / "gallery" / rel


def fetch(name):
    import requests

    if not hasattr(local, "client"):
        local.client = requests.Session()
    dest = path(name)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                r = local.client.get(BASE + name, timeout=(7, 20))
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(0.6)
        if name.endswith(".json"):
            json.loads(r.content)
        else:
            assert r.content[8:12] == b"WEBP"
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.rename(dest)
    return name, hashlib.sha256(dest.read_bytes()).hexdigest()


def manifest(eid):
    return json.loads(path(eid + "/manifest.json").read_text())


def images(m):
    frames = [f for f in m["frames"] if m["observation"] <= f["index"] <= m["contact"]]
    assert (
        frames[0]["index"] == m["observation"] and frames[-1]["index"] == m["contact"]
    )
    indices = np.rint(np.linspace(0, len(frames) - 1, min(16, len(frames)))).astype(int)
    return [frames[i]["src"].split("/data/explorer/", 1)[1] for i in indices]


def batch(series):
    with ThreadPoolExecutor(16) as t:
        jobs = [t.submit(fetch, file) for file in series]
        result = {}
        for i, job in enumerate(as_completed(jobs)):
            k, v = job.result()
            result[k] = v
            if (i + 1) % 100 == 0:
                print(i + 1, len(jobs), flush=True)
    return result


def all_files():
    ids = [x["id"] for x in events()]
    out = batch([eid + "/manifest.json" for eid in ids])
    if "--metadata" in sys.argv:
        frozen = json.loads(
            gzip.decompress((ROOT / "gallery_hashes.json.gz").read_bytes())
        )
        assert all(frozen[k] == v for k, v in out.items())
        print("Verified", len(out), "source manifests.")
        return
    files = [images(manifest(eid)) for eid in ids]
    out.update(batch([frame for clip in files for frame in (clip[0], clip[-1])]))
    out.update(batch([frame for clip in files for frame in clip[1:-1]]))
    frozen = ROOT / "gallery_hashes.json.gz"
    if frozen.exists():
        assert json.loads(gzip.decompress(frozen.read_bytes())) == out
    else:
        frozen.write_bytes(
            gzip.compress(json.dumps(out, sort_keys=True).encode(), mtime=0)
        )
    print("Verified", len(out), "public assets.")


if __name__ == "__main__":
    all_files()
