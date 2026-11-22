"""Recreate the blinded packet in a new folder without exposing response keys."""

import argparse
import csv
import io
import sys
from pathlib import Path

import lance
import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import LANCE


def display(id_, frame, source, folder):
    art = Image.new("RGB", (636, 705), (235, 235, 235))
    draw = ImageDraw.Draw(art)
    labels = [*"ABCD", "REFERENCE", *"EFGH"]
    for j, (image, name) in enumerate(zip(frame, labels, strict=True)):
        x, y = (j % 3) * 212, (j // 3) * 235
        with Image.open(io.BytesIO(source[image])) as raw:
            thumb = ImageOps.contain(
                raw.convert("RGB"), (204, 204), Image.Resampling.LANCZOS
            )
        art.paste(thumb, (x + 106 - thumb.width // 2, y + 102 - thumb.height // 2))
        draw.text((x + 106, y + 218), name, fill="black", anchor="mm", font_size=17)
    art.save(folder / (id_ + ".jpg"), quality=93)


def render(cache, folder):
    with np.load(cache / "rankings.npz") as dataset:
        data = dict(dataset)
    lookup = {tuple(loc): i for i, loc in enumerate(data["source"][:, 2:4])}
    frames = {}
    with Path(__file__).with_name("observations.csv").open() as file:
        for r in csv.DictReader(file):
            i = lookup[int(r["unit"]), int(r["position"])]
            ids = [int(data["options"][i, int(v)]) for v in r["order"]]
            ids.insert(4, int(data["query"][i]))
            frames[r["id"]] = data["image_ids"][ids].tolist()
    needed = sorted({k for v in frames.values() for k in v})
    assert len(needed) == 720
    dataset = lance.dataset(LANCE, version=4)
    imgs = {}
    for start in range(0, len(needed), 100):
        for r in dataset.take(
            needed[start : start + 100], columns=["id", "image"]
        ).to_pylist():
            imgs[r["id"]] = r["image"]
    folder.mkdir(exist_ok=False, parents=True)
    for name, frame in frames.items():
        display(name, frame, imgs, folder)
    prompt = (
        "For each grid choose the one surrounding image most similar to the reference at the center. "
        "Use your own judgment of overall similarity. Report H01,A etc through H80, with one letter "
        "A–H per grid, even if uncertain. Save to answers.csv (headerless) in filename order.\n"
    )
    (folder / "instructions.txt").write_text(prompt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    render(args.cache, args.destination)
