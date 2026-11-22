"""Exploratory transfer to new clips at equal accepted label counts."""

import json
import sys

import numpy as np
from scipy.stats import qmc, rankdata

from study import POS, SCALE, paired, retained_counts, weights_by_prompt


def histogram(v, mask):
    n = (mask[:, :, None] & (v[:, :, None] == SCALE)).sum(1)
    return n / n.sum(1, keepdims=True)


def four_random(votes):
    """Exact distribution of mean rating of four distinct responses, by subset-sum counts."""
    pooled = []
    for row in votes:
        ways = np.zeros((5, 21))
        ways[0, 0] = 1
        for value in row[row > 0].astype(int):
            ways[1:, value:] += ways[:-1, :-value].copy()
        pooled.append(ways[4, 4:] / ways[4].sum())
    return np.stack(pooled)


def raw_models(d):
    """Standalone rankings with uniform tie breaking; the best score is descriptive."""
    y = d["counts"] @ SCALE / d["counts"].sum(1)
    scores = d["ratings"]
    combined = rankdata(scores, axis=0).mean(1)
    report = {}
    for name, v in zip(
        [*d["rating_names"], "mean_rank"],
        np.column_stack((scores, combined)).T,
        strict=True,
    ):
        vals = []
        for f in np.unique(d["folds"]):
            i = d["folds"] == f
            z = v[i]
            k = len(z) // 2
            cutoff = np.sort(z)[-k]
            keep = z > cutoff
            vals.append(
                (y[i][keep].sum() + (k - keep.sum()) * y[i][z == cutoff].mean()) / k
            )
        report[name] = np.mean(vals)
    return report


def learn(d, v, weights, draws_exp):
    folds = d["folds"]
    high = v["score"] >= np.nanquantile(v["score"], 0.75)
    allvotes = histogram(v["ratings"], v["ratings"] > 0)
    top = histogram(v["ratings"], high)
    uniform = qmc.Sobol(len(top), seed=3001).random_base2(draws_exp)
    targets = np.stack((allvotes @ SCALE, top @ SCALE, allvotes @ POS, top @ POS), 1)
    second = np.stack((allvotes @ SCALE**2, top @ SCALE**2), 1)
    given = d["ratings"]
    z = np.column_stack([np.ones(len(given)), given])
    j = np.arange(z.shape[-1])
    out = {}
    for policy, prob in [
        ("full", allvotes),
        ("random", allvotes),
        ("high", top),
        ("four_random", four_random(v["ratings"])),
    ]:
        levels = np.linspace(1, 5, prob.shape[1])
        center = prob @ levels
        if policy == "full":
            sample = center[:, None]
            variance = np.zeros(len(center))
        else:
            sample = levels[(uniform.T[:, :, None] > prob.cumsum(1)[:, None, :]).sum(2)]
            variance = prob @ levels**2 - center**2
        metrics = np.zeros((len(weights), 6))
        for f in np.unique(folds):
            ix = np.flatnonzero(folds == f)
            for start in range(0, len(weights), 16):
                part = slice(start, start + 16)
                wt = weights[part] * (folds != f)
                total = wt.sum(1, keepdims=True)
                rhs = z.T * wt[:, None, :]
                gram = rhs @ z
                var = (
                    gram.diagonal(axis1=1, axis2=2) / total
                    - (gram[:, 0, :] / total) ** 2
                )
                gram[:, j, j] += 10 * var
                operator = z[ix] @ np.linalg.solve(gram, rhs)
                assert np.all(operator[:, :, ix] == 0)
                pred = (operator @ sample).transpose(0, 2, 1)
                draws = weights[part][:, ix]
                selected = retained_counts(pred, draws)
                mass = selected.mean(1) * 2
                metrics[part, :4] += mass @ targets[ix]
                # Expected squared error over training label and target draws exactly.
                mean = operator @ center
                moment2 = (operator * operator) @ variance + mean * mean
                for k in range(2):
                    metrics[part, 4 + k] += (
                        draws * (moment2 - 2 * mean * targets[ix, k] + second[ix, k])
                    ).sum(1)
        keys = ["mean_all", "mean_high", "pos_all", "pos_high", "mse_all", "mse_high"]
        out[policy] = dict(
            zip(keys, (metrics / weights.sum(1, keepdims=True)).T, strict=True)
        )
    return out


def main():
    d = dict(np.load(sys.argv[1]))
    v = dict(np.load(sys.argv[2]))
    count = int(sys.argv[3])
    assert np.array_equal(d["ids"], v["ids"])
    result = learn(d, v, np.ones((1, len(d["ids"]))), 13)
    point = {k: {q: l[0] for q, l in p.items()} for k, p in result.items()}
    weights = weights_by_prompt(d["groups"], d["folds"], count)
    estimates = learn(d, v, weights, 7)
    n = (v["ratings"] > 0).sum(1)
    high = (v["score"] >= np.nanquantile(v["score"], 0.75)).sum(1)
    out = {
        "selection": point,
        "samples": 8192,
        "bootstraps": count,
        "standalone": raw_models(d),
        "draws_until_qualified": float(np.mean((n + 1) / (high + 1))),
    }
    for a, b in [
        ("high", "random"),
        ("high", "full"),
        ("random", "full"),
        ("high", "four_random"),
    ]:
        out[a + "_vs_" + b] = paired(point[a], point[b], estimates[a], estimates[b])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
