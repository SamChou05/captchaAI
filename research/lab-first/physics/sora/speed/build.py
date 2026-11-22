"""Join time-flow controls and vote histograms on the immutable Sora clip IDs."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

CATS = ["slow", "normal", "fast"]


def read(file):
    return list(map(json.loads, file.read_text().splitlines()))


def assemble(source, spec):
    data = dict(np.load("../dataset.npz"))
    labs = np.load("labels.npz")
    ids = data["ids"]
    assert np.array_equal(labs["ids"], ids)
    out = {key: data[key] for key in ["ids", "groups", "folds"]}
    out["counts"] = labs["counts"]
    features = {}

    def add(key, probs):
        p = np.array([probs[i] for i in ids])
        assert p.shape == (len(ids), 3) and np.allclose(p.sum(1), 1)
        for name, x in zip(CATS, p.T, strict=True):
            features[key + "_" + name] = x

    scores = json.loads((source / "scores.json").read_text())
    for key in ("qwen_full", "qwen_short", "qwen_still", "codex_full"):
        add(key, {i: scores[i][key] for i in ids})
    keys = json.loads(Path("../pkey.json").read_text())
    with Path("prompt.csv").open() as f:
        rows = list(csv.reader(f))
    vals = {
        keys[int(i) - 1]: np.array([a, b, c], float) / 100 for i, a, b, c, _ in rows
    }
    add("prompt", vals)
    labels = {keys[int(r[0]) - 1]: r[4] for r in rows}
    out["requested"] = np.array([labels[i] for i in ids])
    values = {r["id"]: r["log_speed"] for r in read(spec)}
    features["log_speed"] = np.array([values[i] for i in ids])
    features["abs_log_speed"] = np.abs(features["log_speed"])
    with gzip.open(source / "flow.json.gz", "rt") as f:
        flow = json.load(f)
    for k in flow[ids[0]]:
        features["flow_" + k] = np.array([flow[i][k] for i in ids])
    for k, x in zip(data["rating_names"], data["ratings"].T, strict=True):
        features["physics_" + k] = x
    out["names"] = list(features)
    out["features"] = np.column_stack(list(features.values()))
    assert np.isfinite(out["features"]).all()
    return out


if __name__ == "__main__":
    data = assemble(Path(sys.argv[1]), Path(sys.argv[2]))
    np.savez_compressed("temp.npz", **data)
    Path("temp.npz").replace("dataset.npz")
    print(data["names"][:15])
