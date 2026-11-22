"""Retrieve the pinned original Stanford artifacts and OSF tables."""

import hashlib
import json
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(item):
    name, meta = item
    p = Path(name)
    if p.exists() and sha(p) == meta["sha"]:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".part")
    with urllib.request.urlopen(meta["url"], timeout=80) as r, temp.open("wb") as f:
        shutil.copyfileobj(r, f)
    assert sha(temp) == meta["sha"], name
    temp.replace(p)


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get, json.load(open("sources.json")).items()))


if __name__ == "__main__":
    main()
