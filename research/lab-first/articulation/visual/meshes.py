"""Fetch just the preselected public GLBs and validate their sizes and headers."""

import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def fetch(r):
    path = Path(".work/models") / r["asset"] / "model.glb"
    assert r["url"].startswith("https://aspis.cmpt.sfu.ca/artiverse_viewer/")
    if path.exists():
        data = path.read_bytes()
    else:
        with requests.get(r["url"], stream=True, timeout=75) as res:
            res.raise_for_status()
            data = res.raw.read(r["glb_bytes"] + 1, decode_content=True)
    assert data[:4] == b"glTF" and struct.unpack_from("<II", data, 4) == (2, len(data))
    assert len(data) == r["glb_bytes"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return r["asset"], hashlib.sha256(data).hexdigest()


def main():
    sample = json.loads(Path("sample.json").read_text())
    assets = {r["asset"]: r for r in sample}
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(fetch, assets.values()))
    dest = Path("meshes.sha256.json")
    if dest.exists():
        assert json.loads(dest.read_text()) == hashes
    else:
        dest.write_text(json.dumps(hashes, indent=2) + "\n")
    print(len(hashes), "meshes ready")


if __name__ == "__main__":
    main()
