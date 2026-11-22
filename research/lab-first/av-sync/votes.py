"""One original professional rating versus the separately released benchmark target."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from fetch import records


def load():
    original = defaultdict(list)
    for row in records("annotations.jsonl"):
        original[row["video_path"]].append(row)
    clips = records("bench.jsonl")
    assert len(clips) == 1000
    result = []
    for r in clips:
        ballots = original[r["video_path"]]
        assert ballots and len({b["rater"] for b in ballots}) == len(ballots)
        assert all(b["in_bench"] and b["split"] != "train" for b in ballots)
        result.append(
            {
                **r,
                "votes": [b["score"] if b["related"] else -1 for b in ballots],
                "raters": [b["rater"] for b in ballots],
                "split": ballots[0]["split"],
            }
        )
    return result


def rank_corr(x, y):
    a = rankdata(x, axis=-1)
    b = rankdata(y)
    a -= a.mean(axis=-1, keepdims=True)
    b -= b.mean()
    return (a @ b) / np.sqrt((a * a).sum(axis=-1) * (b @ b))


def pairs(y, d):
    # Expected accuracy, including half-credit ties, integrates independent
    # random choices of one initial reviewer on each of two distinct clips.
    num, den = 0, 0
    ng, dg = 0, 0
    for t in np.unique(y):
        high = d[y == t].sum(axis=0)
        for gap in [0, 0.75]:
            low = d[y < t - gap].sum(axis=0)
            score = high @ (np.cumsum(low) - low / 2)
            n = high.sum() * low.sum()
            if gap == 0:
                num += score
                den += n
            else:
                ng += score
                dg += n
    return num / den, ng / dg


def metrics(x, y):
    # x[i] lists all possible scores for one clip (equal probability).
    values = np.unique(np.concatenate(x))
    probs = np.array(
        [
            np.bincount(np.searchsorted(values, z), minlength=len(values)) / len(z)
            for z in x
        ]
    )
    drawings = np.random.default_rng(5639).random((1000, len(y)))
    scores = np.array(
        [np.asarray(z)[(drawings[:, i] * len(z)).astype(int)] for i, z in enumerate(x)]
    ).T
    rho = rank_corr(scores, y)
    top = []
    for draw, guess in enumerate(scores):
        rng = np.random.default_rng([20260820, 4, 0, draw])
        groups = rng.permutation(len(y))[: len(y) // 4 * 4].reshape(-1, 4)
        truth = y[groups]
        best = truth == truth.max(axis=1, keepdims=True)
        keep = ~best.all(axis=1)
        selected = guess[groups] == guess[groups].max(axis=1, keepdims=True)
        top.append(((best & selected).sum(1) / selected.sum(1))[keep].mean())
    acc, gap = pairs(y, probs)
    return {
        "spearman": rho.mean(),
        "top1_of4": np.mean(top),
        "pair": acc,
        "pair_gap075": gap,
    }


def summarize(rows):
    y = np.array([r["target"] for r in rows])
    votes = [np.array(r["votes"]) for r in rows]
    return {
        key: metrics(x, y)
        for key, x in [
            ("binary_well", [v == 2 for v in votes]),
            ("binary_partial_or_well", [v >= 1 for v in votes]),
            ("ordinal", [np.maximum(v, 0) for v in votes]),
            ("four_ordered", votes),
            ("mean_all", [[np.maximum(v, 0).mean()] for v in votes]),
            ("mean_related", [[v[v >= 0].mean()] for v in votes]),
        ]
    }


if __name__ == "__main__":
    rows = load()
    summary = summarize(rows)
    strict = summarize([r for r in rows if r["split"] == "test"])
    Path("voting.json").write_text(
        json.dumps({"all": summary, "test_only": strict}, indent=2) + "\n"
    )
    print(summary)
