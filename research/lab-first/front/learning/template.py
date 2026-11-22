"""Learn the convention of a second alignment dataset from a few reference assets."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transfer import image_groups


def interval(v, category):
    names, c = np.unique(category, return_inverse=True)
    sizes = np.bincount(c)
    sums = np.bincount(c, weights=v)
    draw = np.random.default_rng(571).integers(len(names), size=(5000, len(names)))
    bs = sums[draw].sum(1) / sizes[draw].sum(1)
    return [v.mean(), *np.percentile(bs, [2.5, 97.5])]


def dataset(d):
    group = image_groups(d)
    ref = d["cano"]
    yaw = d["order"]
    ix = np.arange(len(ref))
    offsets = {
        k: (yaw[ix, ref] - yaw[ix, d[k]]) % 4
        for k in ["curated", "codex", "orient", "joint"]
    }
    category = d["category"]
    candidates = [
        np.flatnonzero((category == name) & (group != g))
        for name, g in zip(category, group)
    ]
    return category, group, offsets, candidates


def calibrate(d, k):
    category, group, offsets, pool = dataset(d)
    columns = []
    rows = {m: [] for m in offsets}
    for i, avail in enumerate(pool):
        if len(np.unique(group[avail])) < k:
            continue
        options = np.array(
            [z for z in combinations(avail, k) if len(np.unique(group[list(z)])) == k]
        )
        columns.append(i)
        for model, delta in offsets.items():
            bins = np.eye(4)[delta[options]].sum(1)
            mode = bins == bins.max(1, keepdims=True)
            success = (mode[:, delta[i]] / mode.sum(1)).mean()
            one = np.mean(delta[avail] == delta[i])
            rows[model].append([delta[i] == 0, one, success])
    out = {"objects": len(columns), "categories": len(np.unique(category[columns]))}
    for model, entries in rows.items():
        before, one, final = np.array(entries).T
        out[model] = {
            "raw": before.mean(),
            "single": one.mean(),
            "match": final.mean(),
            "gain": interval(final - before, category[columns]),
            "after_first": interval(final - one, category[columns]),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    args = ap.parse_args()
    with np.load(args.input) as file:
        d = dict(file)
    print(json.dumps({k: calibrate(d, k) for k in [1, 3]}, indent=2))
