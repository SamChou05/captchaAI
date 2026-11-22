"""Does a wrong click identify a distractor that other listeners also choose?"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from evaluate import SEEDS, load


def features(rows):
    data = []
    for r in rows:
        t = r["target"]
        u = np.ones(12)
        u[t] = 0
        u /= 11
        ranked = np.zeros(12)
        ranked[r["rank"]] = [0.65, 0.25, 0.1]
        parts = []
        for p in [
            u,
            ranked,
            r["clip"],
            *r["historical"].values(),
            *r["reported"].values(),
        ]:
            q = np.array(p)
            q[t] = 0
            parts.append(q / q.sum() if q.sum() > 0 else u)
        data.append(np.stack(parts, axis=1))
    return np.stack(data)


def fit(f, counts, idx, other):
    c = counts[idx]
    n = c.sum(axis=1)
    g = c / np.maximum(n[:, None], 1)
    x = f[idx] * np.sqrt(n[:, None, None])
    y = g * np.sqrt(n[:, None])
    dim = x.shape[-1]
    a = np.vstack([x.reshape(-1, dim), 100 * np.ones((1, dim)), 0.1 * np.eye(dim)])
    b = np.r_[y.ravel(), 100, np.zeros(dim)]
    w, _ = nnls(a, b)
    w = w / w.sum()
    return f[other] @ w


def wins(y, p):
    mx = p.max(-1, keepdims=True)
    hits = np.isclose(p, mx, rtol=0.0, atol=1e-9)
    return (y * hits).sum(-1) / hits.sum(-1)


def agg(v, s):
    numerator = v.sum(axis=0)
    denominator = s.sum(axis=0)
    values = numerator.sum() / denominator.sum()
    draws = np.random.default_rng(235).integers(12, size=(5000, 12))
    boot = numerator[draws].sum(axis=1) / denominator[draws].sum(axis=1)
    return values, boot


def run(pool):
    rows = load(pool)
    t = np.array([r["target"] for r in rows])
    norm = np.array([r["norm"] for r in rows])
    f = features(rows)
    people = sorted({v["person"] for r in rows for v in r["votes"]})
    v = np.zeros((len(rows), len(people), 12))
    for i, r in enumerate(rows):
        for x in r["votes"]:
            v[i, people.index(x["person"]), x["response"]] = 1.0
    s = round(0.6 * len(people))
    all_results = defaultdict(list)
    rng = np.random.default_rng(5160)
    for seed in SEEDS:
        pe = np.random.default_rng(seed).permutation(len(people))
        c = v[:, pe[:s]].sum(axis=1)
        n = c.sum(axis=1)
        y = v[:, pe[s:]].sum(axis=1)
        keep = n >= 3
        y[np.arange(len(t)), t] = 0
        y[~keep] = 0
        wrong = c.copy()
        wrong[np.arange(len(t)), t] = 0
        pred = np.zeros_like(c)
        for k in range(4):
            te = t % 4 == k
            tr = ~np.isin(norm, norm[te])
            pred[te] = fit(f, wrong, tr, te)
        outcomes = {
            "auto": wins(y, pred),
            "fresh": wins(y, f[:, :, 1]),
            "count": y.sum(axis=1),
        }
        # Exact k=1 expectation; random subsets for k=3.
        one = np.eye(12)
        update = np.repeat(one[None], len(rows), axis=0)
        update[np.arange(len(t)), t] = 0
        outcomes["plus1"] = (
            wins(y[:, None, :], pred[:, None, :] * 4 + update)
            * c
            / np.maximum(n[:, None], 1)
        ).sum(axis=1)
        three = np.zeros(len(rows))
        for i in np.flatnonzero(keep):
            draws = rng.multivariate_hypergeometric(c[i].astype(int), 3, size=160)
            draws[:, t[i]] = 0
            three[i] = np.mean(wins(y[i], pred[i] * 4 + draws))
        outcomes["plus3"] = three
        for name, data in outcomes.items():
            all_results[name].append(np.bincount(t, weights=data, minlength=12))
    den = np.array(all_results.pop("count"))
    ref, boot = agg(np.array(all_results["auto"]), den)
    result = {}
    for name, mat in all_results.items():
        score, draw = agg(np.array(mat), den)
        result[name] = dict(
            top_wrong=float(score),
            gain=[
                float(score - ref),
                *np.percentile(draw - boot, [2.5, 97.5]).tolist(),
            ],
        )
    return result


def main():
    res = {p: run(p) for p in ["calibration", "tan"]}
    Path("results/foils.json").write_text(json.dumps(res, indent=2) + "\n")
    print(res)


if __name__ == "__main__":
    main()
