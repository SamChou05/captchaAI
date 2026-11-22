"""Fetch the 16 CC BY study assets beside this manifest, verifying all source hashes."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


def fetch(spec):
    path = dest / spec["local"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert sha256(path.read_bytes()).hexdigest() == spec["sha256"]
        return
    with urlopen(spec["url"], timeout=60) as r:
        blob = r.read()
    assert sha256(blob).hexdigest() == spec["sha256"]
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else root
    manifest = (root / "manifest.json").read_bytes()
    files = [v for case in json.loads(manifest) for v in case["clips"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))
    if dest.resolve() != root:
        (dest / "manifest.json").write_bytes(manifest)
        (dest / "README.md").write_bytes((root / "README.md").read_bytes())
    print("Verified", len(files), "clips")
