"""Do a few people's first moves reveal how others will fare on the same new level?"""

import itertools
import json

import numpy as np
from scipy.linalg import solve

from analysis import aggregate, boot, format_scores, pairs, parse_model, target
from players import POLICIES

DRAWS = 96
OUT = ["solved", "shortest", "plus2"]


def values(d, p):
    m = parse_model(d)
    xy = []
    tap = np.zeros((len(d["board"]), 4))
    swipe = np.zeros((len(d["board"]), 4))
    for k, name in enumerate(d["names"]):
        st = dict(np.load("state/" + name + ".npz"))
        actions = st["action"][0]
        legal = actions >= 0
        act = actions[legal]
        cars = act // 9
        x = st["features"][0, legal]
        length = st["left"][0]
        path = st["left"] + st["start"] <= length
        n = np.sum(st["action"][path] >= 0, 1)
        good = x[:, 0] > 0
        probs = st["models"][0, legal, 4]
        fit = p["success"][0, k, : len(POLICIES), 0, :]
        retain = np.array([0, 2, 3, 4, 5, 6, 7])
        vals = np.log10(fit[retain].clip(1e-25, 1)).ravel()
        xy.append(
            np.r_[
                length,
                np.log1p(st["nstates"]),
                np.log1p(path.sum()),
                n.mean(),
                len(act),
                len(set(cars)),
                np.log1p(st["aosize"][0]),
                st["b"][0],
                good.sum(),
                len(set(cars[good])),
                probs.max(),
                probs[good].sum(),
                -np.sum(probs * np.log(probs.clip(1e-15, 1))),
                m[k, 2],
                vals,
            ]
        )
        for ix in np.flatnonzero(d["board"] == k):
            i = d["first"][ix]
            car = d["piece"][ix]
            same = cars == car
            tap[ix] = [car < 0, not same.any(), good[same].any(), probs[same].sum()]
            swipe[ix] = [
                i < 0,
                good[i] if i >= 0 else False,
                probs[i] if i >= 0 else 0,
                abs(act[i] % 9 - 4) if i >= 0 else 0,
            ]
    clock = np.column_stack(
        [
            np.log1p(np.nan_to_num(d["touch"], nan=30).clip(0, 30)),
            np.log1p(np.nan_to_num(d["elapsed"] - d["touch"], nan=5).clip(0, 5)),
        ]
    )
    target = np.column_stack([d[x] for x in OUT]).astype(float)
    return np.array(xy), dict(
        tap=tap,
        swipe=np.column_stack([tap, swipe]),
        clock=clock,
        full_gesture=np.column_stack([tap, swipe, clock]),
        trial=target,
    )


def observations(d, role, what, k):
    rng = np.random.default_rng(990)
    values = []
    for b in range(len(d["names"])):
        ii = np.flatnonzero((d["board"] == b) & (d["panel"] == role))
        idx = rng.random((DRAWS, len(ii))).argsort(1)[:, :k]
        x = what[ii[idx]].mean(1)
        values.append(x)
    return np.stack(values, 1)


def make_model(d, X, y, alpha=10):
    fold = d["fold"]
    rep, n, dim = X.shape
    res = np.zeros((rep, n, y.shape[1]))
    m = min(rep, 16)
    for f in set(fold):
        ix = fold != f
        arr = X[:m, ix].reshape(-1, dim)
        ys = np.tile(y[ix], (m, 1))
        loc = arr.mean(0)
        scale = arr.std(0).clip(0.01)
        train = (arr - loc) / scale
        test = (X[:, ~ix] - loc) / scale
        y0 = ys.mean(0)
        beta = solve(
            train.T @ train + np.eye(dim) * alpha * m,
            train.T @ (ys - y0),
            assume_a="pos",
        )
        res[:, ~ix] = test @ beta + y0
    return res


def predictions(d, base, signals, prior, review):
    y = np.stack(
        [
            signals["trial"][(d["panel"] == prior) & (d["board"] == i)].mean(0)
            for i in range(len(base))
        ]
    )
    out = {}
    out["static"] = make_model(d, base[None], y)
    out["length"] = make_model(d, base[None, :, :1], y)
    out["codex"] = np.tile(base[None, :, 13, None], (1, 1, len(OUT)))
    for k in (1, 3, 8):
        for name, raw in signals.items():
            cur = observations(d, review, raw, k)
            x = np.concatenate(
                [np.broadcast_to(base, (len(cur), *base.shape)), cur], axis=2
            )
            out[name + str(k)] = make_model(d, x, y)
            if name == "trial":
                out["unadjusted" + str(k)] = cur
    return out


def run(d, p):
    x, obs = values(d, p)
    w, z = boot(d)
    i, j = pairs(d)
    obsout = {name: [] for name in OUT}
    for prior, review, t in itertools.permutations(range(3)):
        vals = predictions(d, x, obs, prior, review)
        methods = list(vals)
        p0 = np.stack(np.broadcast_arrays(*vals.values())).transpose(2, 0, 1, 3)
        for pos, name in enumerate(OUT):
            y = target(d, w, t, name)
            obsout[name].append(aggregate(z, y, p0[:, :, :, pos], i, j))
    return {
        name: format_scores(methods, np.mean(a, axis=0), "static")
        for name, a in obsout.items()
    }


if __name__ == "__main__":
    d = dict(np.load("trials.npz"))
    p = dict(np.load("players.npz"))
    print(json.dumps(run(d, p), indent=2))
