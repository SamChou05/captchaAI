"""Decision metrics and paired intervals conditional on fitted models."""

import numpy as np


def confusion(y, p, base=None):
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=float)
    tp = float(p[y].sum())
    fp = float(p[~y].sum())
    fn = y.sum() - tp
    tn = (~y).sum() - fp
    result = dict(tp=tp, fp=fp, fn=fn, tn=tn, correct=tp + tn)
    if base is not None:
        base = np.asarray(base, dtype=bool)
        result["fixed_miss"] = float(p[y & ~base].sum())
        result["fixed_false_alarm"] = float((1 - p)[~y & base].sum())
        result["added_miss"] = float((1 - p)[y & base].sum())
        result["added_false_alarm"] = float(p[~y & ~base].sum())
    return result


def correct(y, positive):
    return np.where(y, positive, 1.0 - positive)


def boot(group):
    u, inv = np.unique(group, return_inverse=True)
    n = len(u)
    w = (
        np.random.default_rng(28124)
        .multinomial(n, np.ones(n) / n, size=8000)[:, inv]
        .astype(float)
    )
    return w / w.sum(axis=1, keepdims=True)


def ci(w, value):
    return np.r_[np.mean(value), np.quantile(w @ value, [0.025, 0.975])].tolist()


def gain(w, y, a, b):
    return ci(w, correct(y, a) - correct(y, b))


def forced(p, base):
    return np.where(p == 0.5, base, p > 0.5)
