"""Fetch original public GeckoNum Task 3 images using the actual annotated keys."""

import csv
import gzip
import hashlib
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
BASE = "https://storage.googleapis.com/geckonum_t2i_benchmark/"
local = threading.local()


def source():
    with zipfile.ZipFile(ROOT / "task3.zip") as z:
        for name in sorted(z.namelist()):
            yield from csv.DictReader(z.read(name).decode().splitlines())


def name(r):
    ext = "jpg" if r["model"] == "muse_b" else "png"
    return f"{r['model']}/{r['image_id']}.{ext}"


def file(image):
    return ROOT / "cache/images" / image


def fetch(key):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    dest = file(key)
    if not dest.exists():
        for i in range(4):
            try:
                r = local.session.get(BASE + key, timeout=(12, 35))
                if r.status_code == 404:
                    return key, None
                r.raise_for_status()
                Image.open(BytesIO(r.content)).verify()
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                break
            except Exception:
                if i == 3:
                    raise
                time.sleep(1)
    return key, hashlib.sha256(dest.read_bytes()).hexdigest()


def main():
    jobs = {name(r) for r in source()}
    assert len(jobs) == 1975

    def order(k):
        pid = k.split("geckonum_")[1].split("_")[0]
        return (int(pid) not in [1021, 1022, 1024, 1025], k.startswith("dalle"), pid, k)

    with ThreadPoolExecutor(20) as ex:
        completed = {}
        tasks = [ex.submit(fetch, k) for k in sorted(jobs, key=order)]
        for i, f in enumerate(as_completed(tasks)):
            key, sha = f.result()
            completed[key] = sha
            if (i + 1) % 100 == 0:
                print(i + 1, flush=True)
    frozen = ROOT / "image_hashes.json.gz"
    if frozen.exists():
        assert completed == json.loads(gzip.decompress(frozen.read_bytes()))
    else:
        frozen.write_bytes(
            gzip.compress(json.dumps(completed, sort_keys=True).encode(), mtime=0)
        )
    print("missing", sum(s is None for s in completed.values()), flush=True)


if __name__ == "__main__":
    main()
