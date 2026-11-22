"""Train a human-like move predictor from one opening or longer gameplay traces."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from board import fit, folds, metrics, predict, read, summarize

DRAWS = 10


def train(d):
    n = len(d["y"])
    rng = np.random.default_rng(513)
    stats = defaultdict(lambda: np.zeros((n, 3)))
    for k, p in d["probs"].items():
        stats[k] = metrics(p, d["y"])
    count = []
    hit = np.zeros(n)
    for tr, te, hist in folds(d):
        hit[te] += 1
        pool = tr[d["turn"][tr] == 0]
        lengths = np.bincount(d["match"])
        watch = tr[d["has_watch"][tr]]
        for _ in range(DRAWS):
            ix = rng.choice(pool, 128, replace=False)
            keep = tr[np.isin(d["match"][tr], d["match"][ix])]
            three = keep[d["turn"][keep] < 3]
            random = ix + rng.integers(lengths[d["match"][ix]])
            view = rng.choice(watch, min(len(watch), 128), replace=False)
            obs = np.stack(
                [d["watch"][i][rng.integers(len(d["watch"][i]))] for i in view]
            )
            one = np.eye(100)[obs[:, 0]]
            five = np.mean(np.eye(100)[obs], axis=1)
            short = len(view) // 5
            count.append([len(pool), len(three), len(keep), len(view), len(hist)])
            arms = {
                "opening": fit(d, ix),
                "random_step": fit(d, random),
                "first_three": fit(d, three),
                "full_match": fit(d, keep),
                "temp_opening": fit(d, ix, temperature=True),
                "synthetic_depth": fit(d, ix, d["probs"]["depth3"][ix]),
                "synthetic_intuitive": fit(d, ix, d["probs"]["intuitive"][ix]),
                "synthetic_expert": fit(d, ix, d["probs"]["expert"][ix]),
                "ttt": fit(d, hist),
                "watch_first": fit(d, view, one),
                "watch_five": fit(d, view, five),
                "watch_five_budget": fit(d, view[:short], five[:short]),
                "watch_actual": fit(d, view),
            }
            for name, b in arms.items():
                stats[name][te] += metrics(predict(d, te, b), d["y"][te]) / DRAWS
        print(len(te), flush=True)
    assert np.all(hit == (d["game"] != 1))
    arr = np.array(count)
    budget = {
        "labels": ["pool", "first_three", "all", "watch", "ttt"],
        "mean": arr.mean(0).tolist(),
        "minimum": arr.min(0).tolist(),
        "maximum": arr.max(0).tolist(),
    }
    return stats, budget


def main():
    d = read()
    stats, budget = train(d)
    comparisons = {
        "opening": list(stats),
        "random_step": ["intuitive", "prior", "opening", "full_match"],
        "watch_first": [
            "intuitive",
            "prior",
            "random_step",
            "watch_five",
            "watch_five_budget",
            "watch_actual",
        ],
    }
    result = {"metrics": ["nll", "brier", "top1"], "budget": budget}
    masks = {
        "opening": d["turn"] == 0,
        "second": d["turn"] == 1,
        "later": d["turn"] >= 1,
        "watch": d["has_watch"],
    }
    for k, use in masks.items():
        idx = np.flatnonzero((d["game"] != 1) & use)
        result[k] = summarize(d, idx, stats, comparisons)
    Path("moves.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
