"""Test a reward predictor for selecting clearer clue-and-display pairs in CoGen."""

import argparse
import itertools
import json
from collections import defaultdict

import numpy as np


def folds(values, k, seed):
    labels = np.unique(values)
    np.random.default_rng(seed).shuffle(labels)
    assignments = {v: i % k for i, v in enumerate(labels)}
    return np.array([assignments[v] for v in values])


def ridge(xtrain, ytrain, xtest):
    mean = xtrain.mean(axis=0)
    scale = xtrain.std(axis=0).clip(1e-6)
    x = (xtrain - mean) / scale
    prior = ytrain.mean(axis=0)
    slopes = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ (ytrain - prior))
    return (xtest - mean) / scale @ slopes + prior


def predictions(d, sizes, reps):
    now = d["phase"] == 4
    target = d["target"]
    y = (target == d["human"]).astype(float)
    f = dict(zip(d["columns"], d["features"].T))
    teacher = f["self_p"]
    synthetic = (d["sim"][:, :, 1].argmax(axis=1) == target).astype(float)
    shape = folds(d["gt_target"], 5, 1994)
    who = folds(d["listener"], 2, 2216)
    n = now.sum()
    all_labels = {"human": y, "self": teacher, "lexical": synthetic}
    output = {
        k: np.tile(f[k][now], (reps, 1))
        for k in ["self_p", "peak_gain", "centroid_gain"]
    }
    output["random"] = np.full((reps, n), 0.5)
    for count in sizes:
        for label in all_labels:
            output[f"{count}_{label}"] = np.full((reps, n), np.nan)
    history = bool(np.any(~now))
    if history:
        output["history"] = np.full((reps, n), np.nan)
        output["history_plus_256"] = np.full((reps, n), np.nan)
    labels = np.column_stack(list(all_labels.values()))
    x = d["features"]
    for a, b in itertools.product(range(5), range(2)):
        test = (shape == a) & (who == b) & now
        ids = np.where(test[now])[0]
        training = (shape != a) & (who != b)
        old = np.where(training & ~now)[0]
        new = np.where(training & now)[0]
        assert len(new) >= max(sizes)
        rng = np.random.default_rng(11369 + 10 * a + b)
        if history:
            output["history"][:, ids] = ridge(x[old], y[old], x[test])
        for seed in range(reps):
            perm = rng.permutation(new)
            for count in sizes:
                selected = perm[:count]
                out = ridge(x[selected], labels[selected], x[test])
                for k, score in zip(all_labels, out.T):
                    output[f"{count}_{k}"][seed, ids] = score
            if history:
                selected = np.r_[old, perm[:256]]
                output["history_plus_256"][seed, ids] = ridge(
                    x[selected], y[selected], x[test]
                )
    assert all(np.isfinite(scores).all() for scores in output.values())
    return y[now], who[now], output


def make_pairs(d, who):
    groups = defaultdict(list)
    for i, t in enumerate(d["gt_target"]):
        groups[t, who[i]].append(i)
    pairs = []
    for items in groups.values():
        for a, b in itertools.combinations(items, 2):
            if d["listener"][a] != d["listener"][b] and d["chat"][a] != d["chat"][b]:
                pairs.append((a, b))
    a, b = np.array(pairs).T
    groups, shape = np.unique(d["gt_target"][a], return_inverse=True)
    return a, b, shape


def compare(d, sizes, reps):
    y, who, preds = predictions(d, sizes, reps)
    now = d["phase"] == 4
    current = {k: v[now] for k, v in d.items() if k != "columns"}
    a, b, g = make_pairs(current, who)
    results = {}
    scores = {}
    for name, p in preds.items():
        winprob = (np.sign(p[:, a] - p[:, b]).mean(axis=0) + 1) / 2
        gain = winprob * y[a] + (1 - winprob) * y[b]
        z = np.bincount(g, weights=gain) / np.bincount(g)
        order = np.argsort(-p, axis=1, kind="stable")
        scores[name] = z
        results[name] = {
            "pair": z.mean(),
            "top_half": y[order[:, : len(y) // 2]].mean(),
            "brier": ((np.clip(p, 0, 1) - y) ** 2).mean(),
        }
        if name in ["peak_gain", "centroid_gain", "random"]:
            results[name].pop("brier")
        if name == "random":
            results[name]["top_half"] = y.mean()
    n = g.max() + 1
    draw = np.random.default_rng(8654).integers(n, size=(5000, n))
    delta = {}
    for size in sizes:
        name = f"{size}_human"
        baselines = [
            "self_p",
            "peak_gain",
            "centroid_gain",
            f"{size}_self",
            f"{size}_lexical",
        ]
        for prev in baselines:
            z = scores[name] - scores[prev]
            delta[name + " vs " + prev] = [
                z.mean(),
                *np.percentile(z[draw].mean(1), [2.5, 97.5]),
            ]
    if "history_plus_256" in scores:
        z = scores["history_plus_256"] - scores["history"]
        delta["more after history"] = [
            z.mean(),
            *np.percentile(z[draw].mean(1), [2.5, 97.5]),
        ]
    return {
        "screens": len(y),
        "pairs": len(g),
        "targets": int(n),
        "listeners": len(np.unique(current["listener"])),
        "matched_screens": len(np.unique(np.r_[a, b])),
        "metrics": results,
        "pair_difference": delta,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features")
    args = parser.parse_args()
    with np.load(args.features) as d:
        result = compare(dict(d), [64, 256, 1024], 30)
    print(json.dumps(result, indent=2))
