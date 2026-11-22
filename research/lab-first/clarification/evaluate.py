"""Conditional choice models and paired query-family uncertainty."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import digest, family


def fold(q):
    return int(digest("fold04", family(q)), 16) % 5


def favorite(x):
    a = np.asarray(x)
    mask = a == np.max(a)
    return mask / mask.sum()


# A row represents a possible observed proxy choice or genuine click.
# In the likelihood and evaluation each row is weighted by its probability.
def build(cases, name):
    x = []
    y = []
    mask = []
    mass = []
    index = []
    for i, c in enumerate(cases):
        n = len(c["y"])
        a = c["x"][name]
        if isinstance(a, np.ndarray):
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            a = [(1.0, a)]
        for pr, z in a:
            if pr <= 0:
                continue
            x.append(np.pad(z - z.mean(axis=0), ((0, 8 - n), (0, 0))))
            y.append(np.pad(c["y"], (0, 8 - n)))
            mask.append(np.arange(8) < n)
            mass.append(pr)
            index.append(i)
    return np.stack(x), np.stack(y), np.stack(mask), np.array(mass), np.array(index)


def fit(x, y, mask, freq):
    scale = np.sqrt(
        np.average((x * x).sum(1) / mask.sum(1)[:, None], axis=0, weights=freq)
    )
    scale = np.maximum(scale, 1e-4)
    x = x / scale

    def loss(w):
        lp = log_softmax(np.where(mask, x @ w, -1e5), axis=-1)
        obj = -((lp * y).sum(1) @ freq) + 2 * (w @ w)
        gradient = np.einsum("ij,ijk->k", (np.exp(lp) - y) * freq[:, None], x) + 4 * w
        return obj, gradient

    opt = minimize(loss, np.zeros(x.shape[-1]), method="L-BFGS-B", jac=True)
    assert opt.success, opt.message
    return opt.x / scale


def measure(cases, name, raw=False):
    # Query-family holdout on Duo. Fit on all Duo for the separate reserve.
    x, y, mask, pr, idx = build(cases, name)
    counts = Counter(c["q"] for c in cases)
    weights = np.array([1 / counts[c["q"]] for c in cases])
    folds = np.array([5 if c["fresh"] else fold(c["q"]) for c in cases])[idx]
    if raw:
        assert x.shape[-1] == 1
        logits = x[:, :, 0]
    else:
        logits = np.empty(mask.shape)
        for i in np.unique(folds):
            use = (folds != i) & (folds != 5)
            w = fit(x[use], y[use], mask[use], pr[use] * weights[idx[use]])
            logits[folds == i] = x[folds == i] @ w
    probs = softmax(np.where(mask, logits, -1e6), axis=-1)
    top = (probs == probs.max(1, keepdims=True)).astype(float)
    top /= top.sum(1, keepdims=True)
    rewards = np.array([np.pad(c["reward"], (0, 8 - len(c["reward"]))) for c in cases])
    gain = np.array([np.pad(c["gain"], (0, 8 - len(c["gain"]))) for c in cases])
    score = (rewards[idx] * top).sum(1)
    secondary = (gain[idx] * top).sum(1)
    brier = (probs**2 - 2 * probs * y).sum(1) + 1
    assert np.allclose(np.bincount(idx, weights=pr), 1)
    vals = np.column_stack([score, secondary, brier])
    out = np.zeros((len(cases), 3))
    np.add.at(out, idx, pr[:, None] * vals)
    return out


def cluster(cases, results, sub):
    by = defaultdict(list)
    for i, c in enumerate(cases):
        if sub in c["sub"]:
            by[c["q"]].append(i)
    if not by:
        return None
    names = list(results)
    # queries by methods by metrics
    units = np.array([[v[ix].mean(0) for v in results.values()] for ix in by.values()])
    groups, rev = np.unique([family(q) for q in by], return_inverse=True)
    n = len(groups)
    freq = np.random.default_rng(22811).multinomial(n, np.ones(n) / n, size=5000)
    weights = freq[:, rev]
    weights = weights / weights.sum(axis=1, keepdims=True)
    boot = (weights @ units.reshape(len(by), -1)).reshape(5000, len(names), -1)
    ref = names.index("automatic")
    means = units.mean(0)
    limits = np.quantile(boot - boot[:, ref : ref + 1, :], [0.025, 0.975], axis=0)
    contrasts = {
        name: np.array([means[j] - means[ref], limits[0, j], limits[1, j]]).T.tolist()
        for j, name in enumerate(names)
        if name != "automatic"
    }
    return {
        "queries": len(by),
        "choice_sets": sum(len(s) for s in by.values()),
        "families": n,
        "metrics": {name: means[j].tolist() for j, name in enumerate(names)},
        "minus_automatic": contrasts,
    }


def evaluate(cases):
    methods = set.intersection(*[set(d["x"]) for d in cases])
    preds = {n: measure(cases, n, raw=n.startswith("raw_")) for n in sorted(methods)}
    subsets = sorted({s for c in cases for s in c["sub"]})
    return {s: cluster(cases, preds, s) for s in subsets}
