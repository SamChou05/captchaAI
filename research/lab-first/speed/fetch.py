"""Fetch only the selected public files with integrity checks."""

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"


def get(url, start=None, end=None):
    headers = {}
    if start is not None:
        url += f"?part={start}"
        headers = {"Range": f"bytes={start}-{end}"}
    for j in range(4):
        try:
            r = requests.get(url, headers=headers, timeout=(10, 40))
            r.raise_for_status()
            if start is not None:
                assert r.status_code == 206 and len(r.content) == end - start + 1
            return r.content
        except requests.RequestException:
            if j == 3:
                raise
            time.sleep(1 + j)


def fetch(job):
    loc, url, sha, size = job
    dest = CACHE / loc
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True, parents=True)
        temp = dest.with_suffix(dest.suffix + ".part")
        step = 16 * 1024**2
        if size > step and "osf.io" not in url:

            def chunk(a):
                return get(url, a, min(size - 1, a + step - 1))

            with ThreadPoolExecutor(4) as pool, temp.open("wb") as s:
                for raw in pool.map(chunk, range(0, size, step)):
                    s.write(raw)
        else:
            temp.write_bytes(get(url))
        if sha:
            assert hashlib.sha256(temp.read_bytes()).hexdigest() == sha, loc
        temp.replace(dest)
    if sha:
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == sha, loc


def run(*what):
    jobs = json.loads((ROOT / "files.json").read_text())
    jobs = [
        r
        for r in jobs
        if r[0].split("/")[0] in what
        or ("ratings" in what and r[0].endswith((".xlsx", ".csv")))
    ]
    with ThreadPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(fetch, jobs)):
            if i % 25 == 0:
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
