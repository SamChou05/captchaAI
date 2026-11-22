"""Fetch only published scalar grounding traces and reference annotations."""

import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"


def download(u):
    for i in range(3):
        try:
            with urllib.request.urlopen(u, timeout=25) as resp:
                return resp.read()
        except OSError:
            if i == 2:
                raise


def fetch(m):
    path = CACHE / m["local"]
    b = path.read_bytes() if path.exists() else download(m["url"])
    digest = (
        hashlib.sha256(b).hexdigest()
        if m["algo"] == "sha256"
        else hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
    )
    assert digest == m["sha"], m["local"]
    if not path.exists():
        path.write_bytes(b)


def main():
    CACHE.mkdir(exist_ok=True)
    manifest = ROOT / "sources.json"
    files = json.loads(manifest.read_text())
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        list(ex.map(fetch, files))
    print(len(files), "verified")


if __name__ == "__main__":
    main()
