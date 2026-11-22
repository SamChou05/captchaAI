"""Rebuild source labels and, optionally, the exact image subset in a scratch copy."""

import argparse
import hashlib
import json
import struct
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from levels import SHA

LEVELS = "https://gin.g-node.org/fborn/Dataset_Levels/raw/master/processed_data/"
PAIRS = "https://codeload.github.com/Frieda-Josefine/AligNet-Human-Validation-Experiment/zip/refs/tags/v1.01"
IMAGENET = (
    "https://api.kaggle.com/v1/datasets/download/thutrang0620/ilsvrc2012-img-train"
)
RENDITIONS = "https://huggingface.co/datasets/nguyenhieu3205xt/imagenet-r-data/resolve/183dab9901fd46d750d3e8ea9bfce31386fafbce/imagenet-r-data.zip"
LOCAL = threading.local()


def http():
    if not hasattr(LOCAL, "client"):
        session = requests.Session()
        retry = Retry(
            total=3, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504)
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        LOCAL.client = session
    return LOCAL.client


def source(url, dest, digest):
    p = Path(dest)
    if p.exists():
        data = p.read_bytes()
    else:
        res = http().get(url, timeout=45)
        res.raise_for_status()
        data = res.content
    assert hashlib.sha256(data).hexdigest() == digest, dest
    if not p.exists():
        p.write_bytes(data)


def public_labels(photos):
    source(LEVELS + "pruned_processed_dataset.pkl", "pruned.pkl", SHA)
    source(
        LEVELS + "processed_dataset.pkl",
        "processed.pkl",
        "46dab3d20b499caa8306d93e452ed660b0034d2f9afe43504fed2eb6728785ad",
    )
    source(
        PAIRS,
        "pairs.zip",
        "c046c9b7c2078eb72da422a2611f8bb46045808df10d4a89e6336ec0e1dada79",
    )
    with zipfile.ZipFile("pairs.zip") as z:
        for name in z.namelist():
            if name.endswith("/results/AligNet_Human_Validation_results.csv"):
                Path("pair.csv").write_bytes(z.read(name))
            if photos and "/images_revision/" in name and name.endswith(".JPEG"):
                Path("photos", Path(name).name).write_bytes(z.read(name))


def member(url, entry):
    pos, size = entry["offset"], entry["size"]
    assert 0 < size < 12 * 2**20
    length = 30 + len(entry["name"].encode()) + 128 + size
    span = f"{pos}-{pos + length - 1}"
    with http().get(
        url, headers={"Range": "bytes=" + span}, timeout=35, stream=True
    ) as res:
        res.raise_for_status()
        assert res.status_code == 206 and res.headers["Content-Range"].startswith(
            "bytes " + span + "/"
        )
        data = res.raw.read(length)
    assert data.startswith(b"PK\x03\x04")
    method = struct.unpack_from("<H", data, 8)[0]
    nam, extra = struct.unpack_from("<HH", data, 26)
    assert data[30 : 30 + nam].decode() == entry["name"] and extra <= 128
    start = 30 + nam + extra
    raw = data[start : start + size]
    assert len(raw) == size and method in (0, 8)
    if method == 8:
        raw = zlib.decompress(raw, -15)
    return raw


def retrieve(url, manifest):
    src = Path(manifest)
    rows = json.loads(src.read_text())

    def load(entry):
        dest = src.parent / "photos" / entry["file"]
        data = dest.read_bytes() if dest.exists() else member(url, entry)
        assert zlib.crc32(data) == entry["crc"], entry["file"]
        if not dest.exists():
            dest.write_bytes(data)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(load, rows))
    print(f"Checked {len(rows)} members in {manifest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true")
    args = parser.parse_args()
    if args.images:
        for p in ["photos", "followup/photos"]:
            Path(p).mkdir(parents=True, exist_ok=True)
    public_labels(args.images)
    if args.images:
        with http().get(
            IMAGENET, headers={"Range": "bytes=0-0"}, stream=True, timeout=25
        ) as res:
            assert res.status_code == 206
            url = res.url
        retrieve(url, "images.json")
        retrieve(url, "followup/images.json")
        retrieve(RENDITIONS, "renditions.json")
    print("Verified public source labels")


if __name__ == "__main__":
    main()
