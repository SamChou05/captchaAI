"""Geometry for HANDLOOM chains, in native image x-right, y-down pixels."""

import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "traces.jsonl.gz"
SOURCE_DATA = Path("data/real_data/real_data_for_tracer/test")


def read_archive():
    with gzip.open(ARCHIVE, "rt") as stream:
        return {row["record"]: row for row in map(json.loads, stream)}


# The archive can be absent during a full rebuild.
RECORDS = read_archive() if ARCHIVE.exists() else {}
FRESH = [k for k, row in RECORDS.items() if not row["seen_in_train"]]
TEST = {k: row["photo"] for k, row in RECORDS.items()}


def read_source(folder, i):
    path = folder / SOURCE_DATA / f"{i:05}.npy"
    row = np.load(path, allow_pickle=True).item()
    return row["img"], np.asarray(row["pixels"]).reshape(-1, 2).astype(float)


def get(i):
    """Return optional original photo and its annotated span."""
    image = None
    if folder := os.environ.get("HANDLOOM_SOURCE"):
        image, _ = read_source(Path(folder), i)
    return image, np.asarray(RECORDS[i]["truth"], dtype=float)


def lookup(i, mode):
    return np.asarray(RECORDS[i]["paths"][mode], dtype=float)


def waypoints():
    with (ROOT / "waypoints.csv").open() as f:
        return {
            int(r["record"]): (r["id"], np.array([float(r["x"]), float(r["y"])]))
            for r in csv.DictReader(f)
        }


def arc(path):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def sample(path, positions):
    lengths = arc(path)
    return np.stack([np.interp(positions, lengths, col) for col in path.T], axis=-1)


def seed(path):
    return np.rint(sample(path, [0, 12, 24])).astype(int)


def center_stroke(path):
    return sample(path, arc(path)[-1] / 2 + np.array([-12, 0, 12]))
