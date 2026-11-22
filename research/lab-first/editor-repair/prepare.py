"""Download the research releases and align the original scene photographs."""

import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
PLACES = "https://huggingface.co/datasets/dpdl-benchmark/Places365-Validation/resolve/f11b9b3c7ddd678ba92fd6862296b0d42c8723bb/data/"
OFFSET = 799545522
END = 1200257035
ASSETS = {
    "0.parquet": (
        PLACES + "train-00000-of-00005.parquet",
        "d42e989798fa52d6b8de1b1e658d9815494553d68aefcda754bb404fec263ee1",
    ),
    "1.parquet": (
        PLACES + "train-00001-of-00005.parquet",
        "e8e2926ffd9f475b5ff87249d80ba5fe3c097c35b905f801fd6d2c007bf29004",
    ),
    "dataset.sparse": (
        DRIVE + "1f--5ju-vuhxtzXlAvH3VJ7tyHk9rw4Bb",
        "53d37ddf1a7f74f0a21a21fd4d7f1d5874ee0a2768814b3849779177285dea92",
    ),
    "pal22.pth": (
        DRIVE + "1I5FX4wBPxELjxeJ_H34ugK-ALZq_SPj1",
        "bca1b627252bfefbd44fbd47be36fdc67ffc0388fcb30059a5ee4e209ffb9e9b",
    ),
    "uni.pth": (
        DRIVE + "1bGjEKquWa4cZJ6v52NoRfViwKK15U7vd",
        "81879e89f10175bcdfcda4d7ec173e2c7746514a1f02ca12a837dc6c44e164d2",
    ),
    "lama.pt": (
        "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
        "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9",
    ),
}


def download(name):
    url, digest = ASSETS[name]
    path = Path(name)
    offset = OFFSET if name == "dataset.sparse" else 0
    fresh = not path.exists()
    out = path.with_suffix(".part") if fresh else path
    if fresh:
        req = urllib.request.Request(url)
        if offset:
            req.add_header("Range", f"bytes={OFFSET}-{END}")
        with urllib.request.urlopen(req, timeout=180) as response, out.open("wb") as f:
            if offset:
                assert (
                    response.headers.get("Content-Range")
                    == f"bytes {OFFSET}-{END}/{END + 1}"
                )
                f.seek(offset)
            shutil.copyfileobj(response, f)
    with out.open("rb") as f:
        f.seek(offset)
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
    if fresh:
        out.replace(path)


def extract():
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(download, ASSETS))
    eligible = Path(__file__).with_name("eligible.txt").read_text().splitlines()
    with zipfile.ZipFile("dataset.sparse") as z:
        for path in z.namelist():
            if path.startswith(("test/", "val/")) and Path(path).stem in eligible:
                z.extract(path)


def main():
    extract()
    eligible = set(Path(__file__).with_name("eligible.txt").read_text().splitlines())
    dest = Path("aligned")
    dest.mkdir(exist_ok=True)
    records = []
    for shard in [0, 1]:
        i = shard * 7300
        for batch in pq.ParquetFile(f"{shard}.parquet").iter_batches(
            batch_size=64, columns=["image"]
        ):
            for row in batch.to_pylist():
                i += 1
                uid = f"Places365_val_{i:08d}"
                if uid not in eligible:
                    continue
                name = uid + ".png"
                split = next(
                    s for s in ("val", "test") if Path(s, "images", name).exists()
                )
                mask = np.array(Image.open(Path(split, "masks", name))).astype(bool)
                fill = np.array(Image.open(Path(split, "images", name)), dtype="int16")
                photo = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                w, h = photo.size
                if min(w, h) < 512:
                    continue
                # Position determined from geometry only, using the center 512px.
                x, y = (w - 512) // 2, (h - 512) // 2
                photo = photo.crop((x, y, x + 512, y + 512))
                ext_mae = float(
                    np.abs(np.array(photo, dtype=np.int16) - fill)[~mask].mean()
                )
                if ext_mae > 7:
                    continue
                records.append(
                    {
                        "id": uid,
                        "split": split,
                        "width": w,
                        "height": h,
                        "outside_mae": ext_mae,
                    }
                )
                photo.save(dest / name)
    Path("manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    main()
