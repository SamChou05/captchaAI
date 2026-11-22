"""Fetch the two original rating tables and optionally just their indexed photos."""

import csv
import gzip
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sources"
BASE = "https://raw.githubusercontent.com/hughmee/vaquum/fbc168291b5d81a4b68c2ed72dfa0bf4f29b698b/data/"
SOURCE = {
    "images": "847b734d94d0396a64926e55bbc7ca4d47c10e623ab362de3bfe4eafccaf1ab7",
    "human_ratings": "f9e511f9c85b31fb4b62c56e4463c103bfe01f91b7c22ac2805cbbccc4697a1f",
}
FSC = "https://huggingface.co/datasets/isentropic/FSC147/resolve/3e420cb6537e803dd6d4516623ce82a79c0317b8/images_384_VarV2/"
VG = "https://cs.stanford.edu/people/rak248/"
local = threading.local()


def records(which):
    file = DATA / (which + ".csv")
    data = file.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SOURCE[which]
    return list(csv.DictReader(data.decode().splitlines()))


def fetch():
    DATA.mkdir(exist_ok=True)
    for key, expected in SOURCE.items():
        dest = DATA / (key + ".csv")
        if not dest.exists():
            r = requests.get(BASE + dest.name, timeout=35)
            r.raise_for_status()
            assert hashlib.sha256(r.content).hexdigest() == expected
            dest.write_bytes(r.content)
        print(key, len(records(key)))


def path(name):
    return ROOT / "cache/images" / name


def download(row):
    from PIL import Image

    name = row["img_name"]
    dest = path(name)
    if not dest.exists():
        if not hasattr(local, "session"):
            local.session = requests.Session()
        options = (
            [FSC] if row["dataset"] == "fsc" else [VG + "VG_100K/", VG + "VG_100K_2/"]
        )
        for base in options:
            for i in range(3):
                try:
                    r = local.session.get(
                        base + row["original_img_id"] + ".jpg", timeout=(6, 16)
                    )
                    if r.status_code == 404:
                        break
                    r.raise_for_status()
                    Image.open(BytesIO(r.content)).verify()
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    tmp.rename(dest)
                    return name, hashlib.sha256(r.content).hexdigest()
                except (requests.RequestException, OSError, SyntaxError):
                    if i == 2:
                        break
                    time.sleep(1)
        return name, None
    return name, hashlib.sha256(dest.read_bytes()).hexdigest()


def images():
    (ROOT / "cache/images").mkdir(parents=True, exist_ok=True)
    listing = sorted(records("images"), key=lambda r: (r["object"], r["img_name"]))
    out = {}
    with ThreadPoolExecutor(16) as ex:
        jobs = [ex.submit(download, row) for row in listing]
        for i, j in enumerate(as_completed(jobs)):
            key, sha = j.result()
            out[key] = sha
            if (i + 1) % 50 == 0:
                print(i + 1, len([v for v in out.values() if v]), flush=True)
    dest = ROOT / "image_hashes.json.gz"
    if any(v is None for v in out.values()):
        raise OSError(
            "Incomplete photo cache, rerun fetch.py --images to retry missing files."
        )
    if dest.exists() and dest.parent == ROOT:
        assert out == json.loads(gzip.decompress(dest.read_bytes()))
    else:
        dest.write_bytes(
            gzip.compress(json.dumps(out, sort_keys=True).encode(), mtime=0)
        )


if __name__ == "__main__":
    fetch()
    if "--images" in sys.argv:
        images()
