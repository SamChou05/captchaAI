"""Retrieve selected published clips and retain checksums."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def get(kv):
    name, url = kv
    path = Path("videos") / (name + ".mp4")
    if not path.is_file():
        for retry in range(3):
            try:
                r = requests.get(url, timeout=50)
                r.raise_for_status()
                assert b"ftyp" in r.content[:36]
                path.write_bytes(r.content)
                break
            except (requests.RequestException, AssertionError):
                if retry == 2:
                    raise
    return name, hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    urls = json.loads(Path("wanted.json").read_text())
    Path("videos").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        result = dict(pool.map(get, urls.items()))
    Path("hashes.json").write_text(json.dumps(result))
    print(len(result))
