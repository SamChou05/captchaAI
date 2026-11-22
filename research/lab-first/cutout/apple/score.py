"""Score every released first tap against frozen Apple instance masks."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from pack import DIRS, gt, iou

CLICK_HASH = "5ce02e05f7f5517501a0a70e2cc64b77f7c5a0a3b13e34570bbb33406c8be3af"


def read_clicks(path):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == CLICK_HASH
    out = defaultdict(list)
    with path.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["click_type"] == "first" and row["dataset"] in DIRS:
                out[row["dataset"], row["full_stem"]].append(
                    (
                        i,
                        row["device"],
                        int(row["x"]),
                        int(row["y"]),
                        int(row["w"]),
                        int(row["h"]),
                    )
                )
    assert len(out) == 150 and sum(map(len, out.values())) == 7254
    return out


def read_sim(path):
    if not path:
        return {}
    if path.suffix == ".gz":
        out = defaultdict(list)
        with gzip.open(path, "rt") as f:
            for r in csv.DictReader(f):
                if r["kind"] == "simulator":
                    points = out[r["dataset"], r["full_stem"]]
                    assert len(points) == int(r["row_index"])
                    points.append((int(r["x"]), int(r["y"])))
    else:
        rows = map(json.loads, path.read_text().splitlines())
        out = {
            (r["dataset"], r["stem"]): r["points"] for r in rows if r["dataset"] in DIRS
        }
    assert len(out) == 150 and {len(p) for p in out.values()} == {128}
    return out


def center(truth):
    # Exact Euclidean distance to background, with a zero-padded border.
    dist = distance_transform_edt(np.pad(truth, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(dist.argmax(), dist.shape)
    return int(x), int(y)


def measure(dataset, stem, source, mask, apple, hash_value, users, generated):
    with Image.open(source) as photo:
        width, height = photo.size
        computed = hashlib.sha256(photo.convert("RGB").tobytes()).hexdigest()
        assert hash_value is None or computed == hash_value
        hash_value = computed
    truth, valid = gt(mask)
    assert truth.any() and truth.shape == (height, width)
    with np.load(apple) as data:
        ids = data["ids"].tolist()
        maps = data["masks"] >= 0.5
        lookup = data["lookup"]
        all_iou = iou(data["all_foreground"] >= 0.5, truth, valid)
        native = data["native"]
    assert set(np.unique(lookup)) == {0, *ids} and maps.shape == (
        len(ids),
        height,
        width,
    )
    values = {0: 0.0}
    stats = {}
    for key, binary in zip(ids, maps):
        values[key] = iou(binary, truth, valid)
        stats[key] = {
            "area": int(binary.sum()),
            "hits": int((truth & binary).sum()),
            "false_positives": int((~truth & valid & binary).sum()),
            "iou": values[key],
        }
    largest = max(ids, key=lambda k: stats[k]["area"], default=0)
    best = max(values.values())
    cx, cy = center(truth)
    centerid = int(lookup[cy, cx])
    obj = {
        "dataset": dataset,
        "stem": stem,
        "source_hash": hash_value,
        "width": width,
        "height": height,
        "gt_area": int(truth.sum()),
        "instances": stats,
        "largest": largest,
        "largest_iou": values[largest],
        "best_iou": best,
        "all_iou": all_iou,
        "center": [cx, cy],
        "center_id": centerid,
        "center_iou": values[centerid],
    }
    counts = defaultdict(Counter)
    rows = []
    points = [("center", 0, "", cx, cy, width, height)]
    points.extend(("human", *u) for u in users)
    points.extend(
        ("simulator", i, "", x, y, width, height) for i, (x, y) in enumerate(generated)
    )
    for kind, row, device, x, y, w, h in points:
        assert (w, h) == (width, height) and 0 <= x < w and 0 <= y < h
        key = int(lookup[y, x])
        # Pixel center -> normalized top-left origin -> native label.
        assert (
            key
            == native[
                int((y + 0.5) * native.shape[0] / h),
                int((x + 0.5) * native.shape[1] / w),
            ]
        )
        counts[kind][key] += 1
        rows.append(
            {
                "dataset": dataset,
                "full_stem": stem,
                "source_hash": hash_value,
                "kind": kind,
                "row_index": row,
                "device": device,
                "x": x,
                "y": y,
                "in_target": int(truth[y, x]),
                "instances": len(ids),
                "selected_id": key,
                "largest_id": largest,
                "iou": values[key],
                "iou_if_background_largest": values[key or largest],
                "iou_if_background_all": values[key] if key else all_iou,
                "largest_iou": values[largest],
                "center_iou": values[centerid],
                "best_iou": best,
            }
        )
    obj["counts"] = counts
    return obj, rows


def main(args):
    labels = read_clicks(args.clicks)
    generated = read_sim(args.simulator)
    hashes = {}
    if args.sources:
        with args.sources.open() as f:
            hashes = {
                (x["dataset"], x["full_stem"]): x["source_hash"]
                for x in csv.DictReader(f)
                if x["dataset"] in DIRS
            }
        assert set(hashes) == set(labels)
    items = []
    points = []
    for dataset, (dir_image, dir_mask, ext, n) in DIRS.items():
        folder = args.data / dataset
        files = list((folder / dir_image).glob("*"))
        assert len(files) == n
        output = args.apple if dataset == "GrabCut" else args.apple / "Berkeley"
        manifest = {
            Path(r["source"]).stem: r
            for r in json.loads((output / "manifest.json").read_text())
        }
        for photo in sorted(files):
            name = photo.stem
            key = (dataset, name)
            mask = folder / dir_mask / (name + ext)
            path = output / "masks" / (name + ".npz")
            obj, rows = measure(
                dataset,
                name,
                photo,
                mask,
                path,
                hashes.get(key),
                labels[key],
                generated.get(key, []),
            )
            original = manifest[name]
            assert obj["largest_iou"] == original["largest_iou"]
            assert obj["best_iou"] == original["best_iou"]
            assert [s["iou"] for s in obj["instances"].values()] == original[
                "iou_by_id"
            ]
            obj["analysis_ms"] = original["analysis_ms"]
            obj["scaled_ms"] = original["scaled_ms"]
            items.append(obj)
            points.extend(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "objects.jsonl").open("w") as f:
        for obj in items:
            f.write(json.dumps(obj, separators=(",", ":")) + "\n")
    with gzip.open(args.out / "points.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=points[0].keys())
        w.writeheader()
        w.writerows(points)
    print(len(items), len(points))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("../datasets"))
    p.add_argument(
        "--clicks", type=Path, default=Path("../rclicks-HEAD/datasets/clicks.csv")
    )
    p.add_argument("--sources", type=Path)
    p.add_argument("--simulator", type=Path)
    p.add_argument("--apple", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("."))
    main(p.parse_args())
