"""Retrieve the exact 80 reference camera-trap images, one file at a time."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

SRC = "https://storage.googleapis.com/public-datasets-lila/snapshotserengeti-unzipped/"


def download(name):
    dest = Path("photos") / (name.split("/")[-1] + ".jpg")
    if dest.exists():
        return True
    save = dest.with_suffix(".tmp")
    for ext in [".JPG", ".jpg"]:
        code = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "90",
                "--retry",
                "2",
                SRC + name + ext,
                "-o",
                str(save),
            ],
            stderr=subprocess.DEVNULL,
        ).returncode
        if code == 0:
            Image.open(save).verify()
            save.replace(dest)
            return True
    return False


def pack(items):
    bw, bh = 640, 510
    Path("reader").mkdir(exist_ok=True)
    for j in range(0, len(items), 4):
        out = Image.new("RGB", (2 * bw, 2 * bh), "white")
        d = ImageDraw.Draw(out)
        for i, name in enumerate(items[j : j + 4]):
            im = Image.open(Path("photos") / (name.split("/")[-1] + ".jpg"))
            im.thumbnail((bw - 8, bh - 28), Image.Resampling.LANCZOS)
            x = bw * (i % 2) + 4
            y = bh * (i // 2)
            d.text((x, y), str(j + i + 1), fill="black", font_size=18)
            out.paste(im, (x, y + 26))
        out.save(Path("reader") / f"{1 + j // 4:02}.jpg", quality=94)


def main():
    base = "https://storage.googleapis.com/dm-hai-selective-prediction/"
    for name, file in [
        ("deep.pd", "imagewise_df.pd"),
        ("peeps.pd", "participant_df.pd"),
    ]:
        dest = Path(name)
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            subprocess.run(
                ["curl", "--retry", "2", "-fsSL", base + file, "-o", str(tmp)],
                check=True,
            )
            tmp.replace(dest)
    names = (
        pq.read_table("deep.pd", columns=["image_name"])
        .column("image_name")
        .to_pylist()
    )
    np.random.default_rng(22077).shuffle(names)
    Path("photos").mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        success = list(pool.map(download, names))
    print(sum(success), "photos fetched")
    if not all(success):
        print([k for k, v in zip(names, success) if not v])
        return
    Path("keys.json").write_text(json.dumps(names))
    pack(names)


if __name__ == "__main__":
    main()
