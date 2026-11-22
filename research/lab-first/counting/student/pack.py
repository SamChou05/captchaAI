"""Freeze the chosen count and intended-count probability from each pretrained or tuned model."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import source

ROOT = Path(__file__).resolve().parent
RUNS = Path("runs24")


def first():
    d = source()
    test = d["test"]
    with np.load(RUNS / "base.npz") as f:
        scores = {"zero_shot": f["p"][None]}
    scores["strong_teacher"] = d["teacher"][test][None]
    traces = {}
    for arm in sorted(p.stem for p in (RUNS / "51001").glob("*.safetensors")):
        values = []
        traces[arm] = []
        for seed in range(51001, 51009):
            with np.load(RUNS / str(seed) / (arm + ".npz")) as f:
                values.append(f["p"])
                traces[arm].append(
                    {
                        "seed": seed,
                        "epoch": int(f["epoch"]),
                        "usable": int(f["usable"]),
                        "validation": f["val_nll"].tolist(),
                    }
                )
        scores[arm] = np.stack(values)
    with gzip.open(ROOT / "validation.json.gz", "wt") as f:
        json.dump(traces, f)
    return d["target"][test], scores


def compact(target, scores):
    out = {}
    n = len(target)
    for name, p in scores.items():
        assert np.allclose(p.sum(-1), 1) and p.shape[1:] == (n, 10)
        out[name + "__count"] = p.argmax(axis=2).astype("uint8")
        out[name + "__prob"] = p[:, np.arange(n), target]
    return out


def main():
    np.savez_compressed(ROOT / "original.npz", **compact(*first()))
    with gzip.open(ROOT / "external_cases.json.gz", "rt") as f:
        cases = json.load(f)
    for group, rows in cases.items():
        target = np.array([r["target"] for r in rows])
        with np.load(group + "_predictions.npz") as f:
            scores = dict(f)
        assert np.array_equal(scores.pop("ids"), [r["id"] for r in rows])
        np.savez_compressed(ROOT / (group + ".npz"), **compact(target, scores))


if __name__ == "__main__":
    main()
