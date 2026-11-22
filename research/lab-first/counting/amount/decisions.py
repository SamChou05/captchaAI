"""Use a live item's archived votes after a strong reader has seen calibrated examples."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt import OLD, interval
from in_context import read


def expected(p, y, probability, eligible):
    # A new tap gets half the weight. Exact ties choose uniformly.
    patterns = np.array(list(itertools.product([0.0, 1.0], repeat=len(p))))
    chance = np.where(patterns, probability, 1 - probability).prod(1)
    combined = p[None, :] + 0.5 * eligible * (patterns - p[None, :])
    top = combined == combined.max(1, keepdims=True)
    return chance @ (top @ y / top.sum(1))


def analysis(d, ref, answers, kind):
    held = ~np.isin(d["generator"], OLD)
    d = {k: v[held] for k, v in d.items()}
    hits = d["votes"] == d["target"][:, None]
    # Ref team supplies new votes, disjoint remaining team scores all choices.
    reviewer = np.isin(d["workers"], ref)
    assert (~reviewer).any(axis=1).all()
    prob = (reviewer * hits).sum(1) / np.maximum(1, reviewer.sum(1))
    score = (~reviewer * hits).sum(1) / (~reviewer).sum(1)
    prior = np.array([answers[k][kind][u] for k, u in zip(d["id"], d["target"])])
    can = reviewer.any(axis=1)
    ones = np.eye(5, dtype=bool)
    lookup = {}
    for g in sorted(set(d["generator"])):
        values = []
        for f in sorted(set(d["family"])):
            group = []
            for u in [0, 1, 2]:
                mask = (d["generator"] == g) & (d["family"] == f) & (d["target"] == u)
                p = prior[mask]
                if len(p) != 5:
                    continue
                a = can[mask]
                y = score[mask]
                h = prob[mask]
                b = p == p.max()
                one = np.mean([expected(p, y, h, a & k) for k in ones[b]])
                all_five = expected(p, y, h, a)
                group.append([y[b].mean(), one, all_five, a[b].mean(), a.sum()])
            values.append(np.mean(group, axis=0))
        lookup[g] = np.array(values)
    lookup["average"] = np.mean(list(lookup.values()), axis=0)

    def summary(v):
        base, one, many, cost, more = v.T
        return {
            "prior": base.mean(),
            "after_one": one.mean(),
            "one_gain": interval(one - base),
            "after_all": many.mean(),
            "all_gain": interval(many - base),
            "one_cost": cost.mean(),
            "all_cost": more.mean(),
        }

    return {g: summary(v) for g, v in lookup.items()}


if __name__ == "__main__":
    with np.load(sys.argv[1]) as file:
        d = dict(file)
    ids, choices = read(Path(sys.argv[2]))
    print(
        json.dumps(
            {
                k: analysis(d, ids, choices, i)
                for i, k in enumerate(["human_refs", "auto_refs"])
            },
            indent=2,
        )
    )
