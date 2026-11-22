"""Use the review on the clip itself or on a different output for the same prompt."""

import numpy as np
from models import column, numeric, review, textmatrix
from run import write
from scipy.sparse import hstack
from sklearn.linear_model import Ridge
from source import load, pairs


def fit(rows):
    a, b = pairs(rows, order=True, ties=True)
    fold = column(rows, "fold")
    assert np.array_equal(fold[a], fold[b])
    # Each target video counts once overall, irrespective of available partners.
    weight = 1 / np.bincount(a)[a]
    target = np.column_stack([column(rows, "pc"), column(rows, "sa")])[a]
    _, base = numeric(rows)
    methods = {"base": None}
    for name in ("one", "all"):
        v = review(rows, name)
        methods["self_" + name] = v[a]
        methods["partner_" + name] = v[b]
    loss = {k: np.zeros_like(target, dtype=float) for k in methods}
    for f in range(5):
        x = textmatrix(rows, fold != f, base)
        pair = hstack([x[a], x[b]], format="csr")
        mask = fold[a] != f
        for name, s in methods.items():
            n = 1 if s is None else s.shape[1]
            idx = np.repeat(np.arange(len(a)), n)
            tr = mask[idx]
            mat = (
                pair
                if s is None
                else hstack([pair[idx], s.reshape(len(a) * n, -1)], format="csr")
            )
            y = target[idx]
            ridge = Ridge(alpha=3, solver="lsqr", tol=1.0e-7)
            ridge.fit(mat[tr], y[tr], sample_weight=weight[idx][tr] / n)
            pred = ridge.predict(mat[~tr])
            loss[name][~mask] = ((pred - y[~tr]) ** 2).reshape(-1, n, 2).mean(1)
    groups, group = np.unique(column(rows, "group")[a], return_inverse=True)
    size = len(groups)
    w = np.random.default_rng(5243).multinomial(size, np.ones(size) / size, size=5000)
    w = np.vstack([np.ones(size), w])
    denom = w @ np.bincount(group, weights=weight)
    result = dict(ordered_pairs=len(a), prompts=len(groups), clips=len(set(a)))
    for j, key in enumerate(("pc", "sa")):
        stats = {}
        for k, m in loss.items():
            rmse = np.sqrt(w @ np.bincount(group, weights=m[:, j] * weight) / denom)
            if k == "base":
                ref = rmse
            gain = ref - rmse
            stats[k] = dict(
                rmse=rmse[0],
                reduction=[gain[0], *np.quantile(gain[1:], [0.025, 0.975])],
            )
        result[key] = stats
    return result


if __name__ == "__main__":
    write("transfer.json", fit([r for r in load()[1] if r["strict"]]))
