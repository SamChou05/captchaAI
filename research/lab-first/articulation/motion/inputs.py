"""Extract articulation paths and nearby handle centers from a public household subset."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def handle(door, asset, bounds):
    lo, hi = bounds[door["pid"]]
    dim = door["axis_dim"]
    width = door["width"]
    parts = {p["pid"]: p["label"] for p in asset["parts"]}
    pts = []
    for pid, box in bounds.items():
        if parts.get(pid) not in ("handle", "knob"):
            continue
        center = box.mean(0)
        distance = np.linalg.norm(np.maximum(0, np.maximum(lo - center, center - hi)))
        if (
            distance > 0.22 * width
            or abs(center[dim] - door["center"][dim]) > 0.54 * width
        ):
            continue
        pts.append(center.tolist())
    return pts[0] if len(pts) == 1 else None


def fingerprint(bounds):
    boxes = np.array(list(bounds.values()))
    start = boxes.min(axis=(0, 1))
    scale = (boxes.max(axis=(0, 1)) - start).max()
    normalized = np.rint((boxes - start) * (1000 / scale)).astype(int)
    encoded = json.dumps(sorted(normalized.reshape(-1, 6).tolist())).encode()
    return hashlib.sha256(encoded).hexdigest()


def load(root, reader, predictions):
    sys.path.insert(0, str(root.resolve()))
    from geometry import boxes

    assets = {a["id"]: a for a in json.loads((root / "assets.json").read_text())}
    entries = json.loads((root / ".work/hinges.json").read_text())
    readings = {}
    if reader:
        with reader.open() as f:
            votes = {r[0]: r[1] for r in csv.reader(f)}
        lookup = json.loads((root / "packet" / "key.json").read_text())
        assert set(votes) == set(lookup)
        readings = {
            v["source"]: votes[k] == v["pivot_match"] for k, v in lookup.items()
        }
    mapped = {}
    if predictions:
        with predictions.open() as f:
            mapped = {r["id"]: r for r in csv.DictReader(f)}
        assert set(mapped) <= {r["id"] for r in entries}
    records = []
    for door in entries:
        shape = assets[door["asset"]]
        joint = next(q for q in shape["joints"] if q["pid"] == door["pid"])
        assert joint["type"] == "revolute"
        axis = np.asarray(joint["axis"], float)
        axis = axis / np.linalg.norm(axis)
        scene = json.loads(
            (root / ".work" / "models" / shape["id"] / "gltf.json").read_text()
        )
        bounds = boxes(scene)
        point = handle(door, shape, bounds)
        v = {
            k: door[k]
            for k in [
                "id",
                "asset",
                "pid",
                "category",
                "poses",
                "width",
                "center",
                "pred",
                "key",
                "cause",
                "candidate_valid",
            ]
        }
        v.update(
            geometry_hash=fingerprint(bounds),
            asset_key=shape["key"],
            axis=axis.tolist(),
            origin=joint["origin"],
            lo=joint["rangeMin"],
            hi=joint["rangeMax"],
            handle=point,
        )
        if door["id"] in readings:
            v["reader"] = {
                "flat": door["key"] if readings[door["id"]] else 1 - door["key"]
            }
        if door["id"] in mapped:
            answer = mapped[door["id"]]
            v["reader"] = {
                name: int(answer[name + "_pose"]) for name in ("flat", "texture")
            }
        records.append(v)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--reader", type=Path)
    flags.add_argument("--predictions", type=Path)
    args = p.parse_args()
    print(json.dumps(load(args.root, args.reader, args.predictions)))
