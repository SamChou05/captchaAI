"""Fetch only the named assets from the two official public benchmarks."""

import argparse
import gzip
import hashlib
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
GECKO = "https://storage.googleapis.com/geckonum_t2i_benchmark/"
EVAL = "https://huggingface.co/datasets/DY-Evalab/EvalMuse/resolve/fd2087b4bde6486ee1358a4ee546e3ee6c1860a6/"


def original():
    with np.load(ROOT.parent / "transfer" / "cases.npz") as d:
        rows = []
        for key, model, name in zip(d["id"], d["model"], d["image_id"], strict=True):
            ext = "jpg" if model == "muse_b" else "png"
            rows.append(
                {"member": f"{model}/{name}.{ext}", "image_path": f"images/{key}.png"}
            )
        return rows


def fetch(row):
    file = Path(row["image_path"])
    if file.exists():
        if "sha256" in row:
            assert hashlib.sha256(file.read_bytes()).hexdigest() == row["sha256"]
        return
    if "piece" in row:
        start, size = row["offset"], row["bytes"]
        stop = start + size + 1024
        with requests.get(
            EVAL + row["piece"],
            headers={"Range": f"bytes={start}-{stop - 1}"},
            stream=True,
            timeout=60,
        ) as resp:
            assert resp.status_code == 206 and resp.headers["Content-Range"].startswith(
                f"bytes {start}-{stop - 1}/"
            )
            buf = resp.content
        assert buf[:4] == b"PK\x03\x04"
        offset = 30 + sum(struct.unpack_from("<HH", buf, 26))
        raw = buf[offset : offset + size]
        if row["compression"] == 8:
            raw = zlib.decompress(raw, -15)
    else:
        result = requests.get(GECKO + row["member"], timeout=60)
        result.raise_for_status()
        raw = result.content
    if "sha256" in row:
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
    with Image.open(BytesIO(raw)) as source:
        source.verify()
    temp = file.with_suffix(".partial")
    if "sha256" in row:
        temp.write_bytes(raw)
    else:
        with Image.open(BytesIO(raw)) as img:
            img.convert("RGB").save(temp, format="PNG", compress_level=1)
    temp.replace(file)


def main(group):
    if group == "original":
        rows = original()
    else:
        with gzip.open(ROOT / "external_cases.json.gz", "rt") as f:
            rows = json.load(f)[group]
    Path(rows[0]["image_path"]).parent.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(6) as workers:
        list(workers.map(fetch, rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["original", "fresh", "eval"])
    main(parser.parse_args().group)
