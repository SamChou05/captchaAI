"""Match held-out people and current models to independent GeckoNum count labels."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

UNSURE = 10


def count(raw):
    if raw == "10+":
        return 9
    if str(raw).isdigit():
        return min(9, int(raw))
    return UNSURE


def read(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def load(root, files):
    rows = [r for r in read(root / "labels.jsonl") if r["split"] == "test"]
    predictions = {}
    for file in files:
        lookup = {r["id"]: count(r["count"]) for r in read(file)}
        predictions[file.stem] = lookup
        rows = [r for r in rows if r["id"] in lookup]
    data = {
        name: np.array([r[name] for r in rows])
        for name in ["id", "noun", "prompt", "prompt_type", "target"]
    }
    data["truth"] = np.array([[count(v) for v in row["raw_answers"]] for row in rows])
    data["people"] = np.array([r["annot_ids"] for r in rows])
    preds = {
        name: np.array([lookup[key] for key in data["id"]])
        for name, lookup in predictions.items()
    }
    return data, preds


def split(truth, target, k):
    roles = np.array(list(itertools.permutations(range(5), k + 2)))
    picked = truth[:, roles]
    visitor = picked[:, :, k]
    test = picked[:, :, k + 1]
    keys = picked[:, :, :k]
    if k:
        lo = keys.min(-1)
        hi = keys.max(-1)
    else:
        hi = lo = np.broadcast_to(target[:, None], visitor.shape)
    return keys, lo, hi, visitor, test, roles


def summary(mask, metrics, groups):
    # Collapse over roles before bootstrapping paired noun clusters.
    ids, gi = np.unique(groups, return_inverse=True)
    n = len(ids)
    weights = np.bincount(gi, weights=mask.mean(1))
    if weights.sum() == 0:
        return {"coverage": 0}
    draws = np.random.default_rng(44173).integers(n, size=(5000, n))
    counts = weights[draws].sum(axis=1)
    out = {"coverage": float(mask.mean()), "distinct": int(mask.any(1).sum())}
    for name, values in metrics.items():
        sums = np.bincount(gi, weights=(values * mask).mean(axis=1))
        bootstrap = sums[draws].sum(1)[counts > 0] / counts[counts > 0]
        out[name] = [sums.sum() / weights.sum(), *np.percentile(bootstrap, [2.5, 97.5])]
    return out


def run(d, preds):
    truth = d["truth"]
    requested = d["target"]
    result = {
        "n": len(truth),
        "groups": len(np.unique(d["noun"])),
        "raters": len(np.unique(d["people"])),
        "unsure": (truth == UNSURE).mean(),
    }
    for k in range(4):
        _keys, lo, hi, visitor, _, _ = split(truth, requested, k)
        human = (visitor == lo) | (visitor == hi)
        metrics = {
            "human": human,
            "unsure": visitor == UNSURE,
            "intended": lo == requested[:, None],
        }
        for name, p in preds.items():
            ok = (p[:, None] == lo) | (p[:, None] == hi)
            metrics[name] = ok
            metrics["diff_" + name] = human.astype(float) - ok
        exact = (lo == hi) & (hi != UNSURE)
        masks = {"exact": exact}
        if k == 2:
            masks["split"] = (hi == lo + 1) & (hi != UNSURE)
            masks["zero"] = exact & (lo == 0)
            masks["positive"] = exact & (lo > 0)
            masks["large"] = exact & (lo == 9)
            masks["except_corkscrew"] = exact & (d["noun"] != "corkscrew")[:, None]
            masks["small"] = exact & (lo >= 1) & (lo <= 4)
            masks["high"] = exact & (lo >= 5) & (lo <= 8)
            for name in np.unique(d["prompt_type"]):
                masks[name] = exact & (d["prompt_type"] == name)[:, None]
            if "qwen" in preds:
                masks["disagree"] = exact & (preds["qwen"][:, None] != lo)
        for name, mask in masks.items():
            result[f"{k}_{name}"] = summary(mask, metrics, d["noun"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path, nargs="*")
    args = parser.parse_args()
    if args.data.is_dir():
        inputs, models = load(args.data, args.models)
    else:
        with np.load(args.data) as file:
            inputs = {k: file[k] for k in file if not k.startswith("model_")}
            models = {k[6:]: file[k] for k in file if k.startswith("model_")}
    info = run(inputs, models)
    print(json.dumps(info, indent=2))
