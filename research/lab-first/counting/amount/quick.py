"""Compare menu choices with a numerical-count threshold on held-out generators."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keys import verify


def rows(path):
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def codes(folder):
    lookup = json.loads((folder / "mapping.json").read_text())
    out = {}
    for file in (folder / "blind").glob("*/answers.csv"):
        with file.open() as f:
            for item, value in csv.reader(f):
                out[lookup[item]] = int(value)
    return out


def join(folder, model):
    labels = rows(folder / "labels.jsonl")
    ids = [k for k, v in labels.items() if v["family"] >= 15 and v["model"] == model]
    menu = folder / ("menu.jsonl" if model == "dalle_3" else "qwen.jsonl")
    q = rows(menu)
    numeric = rows(folder / "numeric.jsonl")
    yes = rows(folder / "present.jsonl")
    manual = codes(folder)
    d = {
        name: np.array([labels[k][name] for k in ids])
        for name in ["family", "target", "answers", "workers", "image_id"]
    }
    d["qwen"] = np.array([q[k]["probs"] for k in ids])
    d["codex"] = np.eye(5)[[manual[k] for k in ids]]
    d["numeric"] = np.array([numeric[k]["probs"] for k in ids])
    d["yes"] = np.array([yes[k]["probs"][1] for k in ids])
    d["generator"] = np.array([model] * len(ids))
    return d


def bucket(v, cutoff):
    return np.where(v == 0, 0, np.where(v <= cutoff, 2, 3))


def tuning(d):
    train = d["generator"] == "imagen_d"
    values = d["numeric"][train].argmax(1)
    truth = np.array([np.bincount(v, minlength=5) for v in d["answers"][train]])
    weights = truth * (truth - 1)
    merits = []
    for k in range(1, 9):
        pred = bucket(values, k)
        merits.append(weights[np.arange(len(values)), pred].sum())
    return int(np.argmax(merits) + 1)


def result(d):
    k = tuning(d)
    out = {"threshold": k}
    d["threshold"] = np.eye(5)[bucket(d["numeric"].argmax(1), k)]
    d["checked"] = np.eye(5)[
        np.where(d["yes"] < 0.5, 0, np.where(d["numeric"].argmax(1) <= k, 2, 3))
    ]
    for gen in np.unique(d["generator"]):
        subset = {key: v[d["generator"] == gen] for key, v in d.items()}
        out[gen] = verify(subset)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    if args.input.is_dir():
        root = args.input
        sets = [
            join(root, "imagen_d"),
            join(root, "muse_b"),
            join(root / "fresh", "dalle_3"),
        ]
        d = {k: np.concatenate([s[k] for s in sets]) for k in sets[0]}
        if args.save:
            np.savez_compressed(args.save, **d)
    else:
        with np.load(args.input) as file:
            d = dict(file)
    print(json.dumps(result(d), indent=2))
