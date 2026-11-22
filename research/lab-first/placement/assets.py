"""Local paths and OPA source metadata."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
REV = "b83a30fc91be2620aaa387cdcef181cd5cba286d"


def rows(split="test"):
    with (CACHE / (split + ".csv")).open() as f:
        for i, r in enumerate(csv.DictReader(f)):
            fg, bg, x, y, w, h, _scale, label = r["image_filename"][:-4].split("_")
            yield {
                "split": split,
                "id": i,
                "name": r["image_filename"],
                "cat": r["category"],
                "fg": fg,
                "bg": bg,
                "box": [int(z) for z in (x, y, w, h)],
                "label": int(label),
            }


def path(r, key):
    idx = r["bg"] if key == "background" else r["split"] + "_" + str(r["id"])
    return CACHE / key / (str(idx) + ".jpg")
