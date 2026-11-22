"""Cross-fit population preferences using only unlinked comparison votes."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from prepare import subset


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def data():
    d = dict(np.load("cache/session.npz"))
    color = np.load("cache/descriptors.npz")["features"]
    vision = unit(np.load("cache/vision.npy"))
    lo, hi, g, c, letter, a, b = d["table"].T
    collection = letter * 10 + c
    style = collection * 100 + 10 * a + b
    d.update(c=collection, style=style, g=g, letter=letter, lo=a, hi=b)
    # Fixed projection, no representation learning on evaluation images.
    rand = np.random.default_rng(781)
    z = vision @ (
        rand.normal(size=(vision.shape[1], 48)).astype(np.float32) / np.sqrt(48)
    )
    delta = color[hi] - color[lo]
    mean = (color[hi] + color[lo]) / 2
    dx = z[hi] - z[lo]
    cx = (z[hi] + z[lo]) / 2
    family = np.where(collection >= 42, 42, collection)
    d.update(delta=delta, dx=unit(dx), family=family)
    unique, labels = np.unique(style, return_inverse=True)
    onehot = np.eye(len(unique), dtype=float)[labels]
    d["trees"] = np.column_stack(
        [collection, a, b, labels, delta, mean, cx[:, :12], dx[:, :12]]
    )
    d["ridge"] = np.column_stack([onehot, delta * 3, mean, cx, dx * 3])
    return d


def counts(d, history, suppliers):
    x = d["pair"]
    y = d["label"]
    n = len(d["style"])
    pairs = np.r_[x[history].ravel(), x[suppliers, :2].ravel()]
    hits = np.r_[y[history].ravel(), y[suppliers, :2].ravel()]
    keep = (pairs >= 0) & (hits >= 0)
    return np.bincount(pairs[keep], minlength=n), np.bincount(
        pairs[keep], weights=hits[keep], minlength=n
    )


def fit(d, n, yes, tr, te):
    tr = tr & (n > 0)
    rate = yes[tr] / n[tr]
    rf = HistGradientBoostingRegressor(
        learning_rate=0.075,
        max_iter=65,
        max_leaf_nodes=9,
        l2_regularization=5,
        random_state=2,
        early_stopping=False,
    )
    rf.fit(d["trees"][tr], rate, sample_weight=n[tr])
    linear = Ridge(alpha=12)
    linear.fit(d["ridge"][tr], rate, sample_weight=n[tr])
    s = d["style"]
    m = s.max() + 1
    totals = np.bincount(s[tr], weights=n[tr], minlength=m)
    numerator = np.bincount(s[tr], weights=yes[tr], minlength=m)
    prior = (2 + numerator) / (4 + totals)
    return np.column_stack(
        [rf.predict(d["trees"][te]), linear.predict(d["ridge"][te]), prior[s[te]]]
    ).clip(0.03, 0.97)


def population_model(d, history, suppliers, tr):
    inner = d["g"] % 3
    n, yes = counts(d, history, suppliers)
    assert np.all(tr[d["pair"][suppliers, :2]]) and not set(suppliers) & set(history)
    # Training outcomes are never passed to fits for test scenes.
    # Exact counts n,yes on heldout scenes are for a privileged control only.
    pred = np.zeros((len(tr), 3))
    for group in range(3):
        fold = tr & (inner == group)
        pred[fold] = fit(d, n, yes, tr & ~fold, fold)
    pred[~tr] = fit(d, n, yes, tr, ~tr)
    w = tr & (n > 0)
    rank = np.sqrt(n[w])
    x = np.vstack([pred[w] * rank[:, None], np.full((1, 3), 1000.0)])
    target = np.r_[yes[w] / rank, 1000.0]
    weights = nnls(x, target)[0]
    weights /= weights.sum()
    assert not set(d["g"][tr]) & set(d["g"][~tr])
    return n, yes, pred, weights


def run(repeats):
    d = data()
    for f in range(10):
        history, eligible, eval_users, tr = subset(d, f, 10)
        for k in range(repeats):
            path = Path(f"cache/marginal_{f}_{k}.npz")
            if path.exists():
                continue
            suppliers = np.random.default_rng(6031 + f + k * 13).choice(
                eligible, 128, replace=False
            )
            n, yes, pred, weights = population_model(d, history, suppliers, tr)
            np.savez_compressed(
                path,
                prior=pred @ weights,
                models=pred,
                weights=weights,
                n=n,
                yes=yes,
                suppliers=suppliers,
            )
            print(f, k, int(n[tr].sum()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--repeats", type=int, default=3)
    run(cli.parse_args().repeats)
