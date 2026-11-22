"""Decisions, score quality and prompt-cluster uncertainty."""

import numpy as np

from features import matrix


def sign(values):
    return np.where(abs(values) > 1e-10, np.sign(values), 0.0)


def classify(x, truth):
    return 0.5 + 0.5 * sign(x) * truth


def best_four(x, y):
    u = matrix(x).sum(-1)
    top = np.isclose(u, u.max(axis=-1, keepdims=True), rtol=0, atol=1e-10)
    s = 0.5 + matrix(y).sum(-1) / 6
    return (top * s).sum(-1) / top.sum(-1)


def weights(groups):
    ids, ix = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(31590)
    a = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), 5000)[:, ix]
    return a / a.sum(axis=1, keepdims=True)


def interval(w, values, mask=None):
    if values.ndim == 1:
        values = values[:, None]
    if mask is None:
        mask = np.ones_like(values)
    num = (mask * values).sum(1)
    denom = mask.sum(1)
    q = w @ denom
    good = q > 0
    if not np.any(good):
        return None
    ci = np.quantile((w[good] @ num) / q[good], [0.025, 0.975])
    return [round(float(v), 5) for v in (num.sum() / denom.sum(), *ci)]


def means(data, labels, conflict):
    estimates = {}
    for tag, pred in data.items():
        if pred.ndim == 2:
            pred = pred[None, :, :]
        win = classify(pred, labels).mean(0)
        estimates[tag] = dict(
            pair=round(float(win.mean()), 5),
            decisive=round(float(win[labels != 0].mean()), 5),
            conflict=round(float(win[conflict].mean()), 5),
            best_four=round(float(best_four(pred, labels).mean()), 5),
        )
    return estimates


def difference(w, out, controls, y, discord):
    win = {k: classify(data, y).mean(0) for k, data in out.items()}
    four = {k: best_four(data, y).mean(0) for k, data in out.items()}
    diffs = {}
    for lhs, rhs in controls:
        key = lhs + "−" + rhs
        val = win[lhs] - win[rhs]
        diffs[key] = dict(
            pair=interval(w, val),
            decisive=interval(w, val, y != 0),
            conflict=interval(w, val, discord),
            best_four=interval(w, four[lhs] - four[rhs]),
        )
    return diffs
