"""Read the BetterApp human pairs without exposing quality tags to predictors."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PREFIX = "ui screenshot. well-designed. "
PARTS = ("train", "validation", "test")


def read(root):
    items = []
    images = {}
    for split in PARTS:
        f = next((root / "ds1" / "data").glob(split + "-*.parquet"))
        for i, r in enumerate(pq.read_table(f).to_pylist()):
            assert r["caption"].startswith(PREFIX)
            record = {
                "split": split,
                "row": i,
                "task": r["caption"][len(PREFIX) :].strip(),
            }
            for side, img, filename in [
                ("first", "img_good", "filename"),
                ("second", "img_bad", "filename_bad"),
            ]:
                b = r[img]["bytes"]
                key = hashlib.sha256(b).hexdigest()
                images.setdefault(key, b)
                record[side] = key
                record[side + "_file"] = r[filename]
            items.append(record)
    return items, images


def channels(items):
    parent = {}

    def root(key):
        while key in parent and parent[key] != key:
            key = parent[key]
        return key

    for r in items:
        parent[root(r["second"])] = root(r["first"])
    return np.unique([root(r["first"]) for r in items], return_inverse=True)[1]


def src(file):
    parts = Path(file).parts
    if parts[:2] == ("images", "vins"):
        return "/".join(parts[:3])
    return "/".join(parts[:2])


def setup(target, items, images):
    target.mkdir(parents=True, exist_ok=True)
    pics = target / "images"
    pics.mkdir(exist_ok=True)
    for name, img in images.items():
        (pics / name).write_bytes(img)
    (target / "items.json").write_text(json.dumps(items))


if __name__ == "__main__":
    base = Path(".")
    records, images = read(base)
    print(Counter(src(r["first_file"]) for r in records).most_common(8))
    groups = channels(records)
    pools = {}
    for split in PARTS:
        ids = [j for j, v in enumerate(records) if v["split"] == split]
        rows = [records[j] for j in ids]
        same = sum(src(r["first_file"]) == src(r["second_file"]) for r in rows)
        pictures = {r[key] for r in rows for key in ["first", "second"]}
        repeat = Counter(tuple(sorted((r["first"], r["second"]))) for r in rows)
        print(
            split,
            len(rows),
            len(pictures),
            len(set(groups[ids])),
            same,
            len(repeat),
            max(repeat.values()),
        )
        pools[split] = pictures
    print("overlap", len(pools["train"] & pools["test"]))
    setup(base / "clean", records, images)
