"""Which photographs should receive a proposed edit?"""

import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from rank import files, xy
from evaluate import bootstrap, interval

DRAWS = 128
NTRAIN = 16


def build():
    ids, f, table, d = files(False)
    n = len(ids)
    m = d["mask"].reshape(len(d["id"]), -1)
    response = []
    targets = np.zeros((len(d["id"]), 3))
    features = []
    early = []
    outcomes = []
    q = dict(np.load("options.npz"))
    sa = np.load("segments.npz")["auto"].reshape(n, 8, -1)
    for j, v in enumerate(table):
        points = v["index"][:8]
        a, b = points[6:8]
        relevant = d["id"] == ids[j]
        targets[relevant, 0] = m[relevant, a]
        targets[relevant, 1] = d["components"][relevant] == 0
        targets[relevant, 2] = m[relevant, b]
        cond = targets[v["panel"][0]].mean(0)
        early.append(cond)
        modeltarget = targets[v["panel"][1]].mean(0)
        outcomes.append(modeltarget)
        p0 = v["X"][6]
        p1 = v["X"][7]
        # Data are scarce. Use a few interpretable features at the suggestions.
        keys = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        features.append(
            np.r_[
                p0[keys],
                p1[keys],
                sa[j, 6].mean(),
                sa[j, 7].mean(),
                q["confidence"][j],
                np.linalg.norm(xy(np.array([a])) - xy(points[[0, 1, 2, 3, 7]]), axis=1)
                / 96,
                np.linalg.norm(xy(np.array([b])) - xy(points[[0, 1, 2, 3]]), axis=1)
                / 96,
                v["X"][8:584, :3].max(0),
                v["X"][8:584, :3].mean(0),
            ]
        )
        status = v["points"] < 0
        pts = np.maximum(v["points"], 0)
        obj = []
        for h, p in [(6, a), (7, b)]:
            dst = np.linalg.norm(xy(pts) - xy(np.array([p])), axis=1)
            same = np.exp(-(dst**2) / (2 * 7.0**2))
            pos = sa[j, h, pts] * (~status)
            obj.extend([same * (~status), pos])
        obs = np.column_stack([status, *obj, m[v["panel"][2], a], m[v["panel"][2], b]])
        response.append(obs)
    return (
        ids,
        f,
        table,
        d,
        targets,
        np.array(features),
        np.array(early),
        np.array(outcomes),
        response,
    )


def draw(response, k):
    rng = np.random.default_rng(8192)
    inputs = []
    for x in response:
        ii = rng.random((DRAWS, len(x))).argsort(-1)[:, :k]
        assert ii.shape[1] == k
        inputs.append(x[ii].mean(1))
    return np.stack(inputs, axis=1)


def subs(y, stage):
    if stage == "original":
        return y[:1, :, :0]
    if stage == "active":
        return y[:, :, :1]
    if stage == "point":
        return y[:, :, :5]
    if stage == "paint":
        return y[:, :, [0, 5, 6]]
    raise KeyError(stage)


def fit(X, Y, fold):
    rep = len(X)
    steps = min(NTRAIN, rep)
    output = np.empty((rep, X.shape[1], Y.shape[1]))
    for f in np.unique(fold):
        ix = fold != f
        test = ~ix
        xx = X[:steps, ix].reshape(steps * ix.sum(), -1)
        yy = np.tile(Y[ix], (steps, 1))
        tgt = X[:, test].reshape(rep * test.sum(), -1)
        scale = np.maximum(xx.std(0), 1e-5)
        m = Ridge(alpha=32 * steps).fit(xx / scale, yy)
        scores = m.predict(tgt / scale)
        for l in range(Y.shape[1]):
            estimator = HistGradientBoostingRegressor(
                max_iter=50,
                max_leaf_nodes=5,
                min_samples_leaf=17 * steps,
                early_stopping=False,
                l2_regularization=2 * steps,
                random_state=883,
            )
            estimator.fit(xx, yy[:, l])
            scores[:, l] += estimator.predict(tgt)
        output[:, test] = (scores / 2).reshape(rep, test.sum(), Y.shape[1])
    return output


def rank(fold, p):
    share = np.zeros_like(p)
    for h in np.unique(fold):
        subset = fold == h
        vals = p[:, subset]
        amount = 0.5 * sum(subset)
        ix = -int(np.ceil(amount))
        cutoff = np.partition(vals, ix, axis=-1)[:, ix, None]
        tie = vals == cutoff
        better = vals > cutoff
        z = (amount - better.sum(1, keepdims=True)) / tie.sum(1, keepdims=True)
        share[:, subset] = better + tie * z
    return share


def measure(p, fold, mass, targets):
    access = rank(fold, p[:, :, 0]).mean(0)
    recommend = (p[:, :, 0] >= p[:, :, 1]).mean(0)
    one = (p[:, :, 0] >= p[:, :, 2]).mean(0)
    u0, u1, u2 = targets.transpose(2, 0, 1)
    candidates = {
        "selected_half": (mass * u0) @ access / (mass @ access),
        "edit_or_keep": ((mass * u0) @ recommend + (mass * u1) @ (1.0 - recommend))
        / mass.sum(1),
        "best_of_two": ((mass * u0) @ one + (mass * u2) @ (1.0 - one)) / mass.sum(1),
        "brier": (
            mass @ np.square(p[:, :, 0]).mean(0)
            + (mass * u0) @ (1 - 2 * p[:, :, 0].mean(0))
        )
        / mass.sum(1),
    }
    return candidates


def estimate():
    ids, f, entries, d, target, base, early, y, obs = build()
    w, ms = bootstrap(d, ids)
    tx = np.empty((len(w), len(ids), 3))
    for j, item in enumerate(entries):
        t = item["panel"][3]
        vals = w[:, d["worker"][t]]
        tx[:, j] = (vals @ target[t]) / vals.sum(axis=1)[:, None]
    original = np.column_stack([base, early])
    report = {}
    for prior, X in [("photo", base), ("early", original)]:
        methods = {}
        for k in [1, 3]:
            samples = draw(obs, k)
            for kind in ["original", "active", "point", "paint"]:
                if kind == "original" and k > 1:
                    continue
                extra = subs(samples, kind)
                x = np.broadcast_to(X[None], (len(extra), *X.shape))
                pred = fit(np.concatenate([x, extra], -1), y, f)
                key = kind if kind == "original" else kind + str(k)
                methods[key] = measure(pred, f, ms, tx)
        methods["direct_early"] = measure(early[None], f, ms, tx)
        q = np.load("options.npz")
        naive = np.zeros((1, len(X), 3))
        naive[0, :, 0] = q["confidence"] / 2
        naive[0, :, 1] = 1.0 - naive[0, :, 0]
        methods["codex"] = measure(naive, f, ms, tx)
        result = {
            "score": {
                name: {k: float(v[0]) for k, v in vals.items()}
                for name, vals in methods.items()
            }
        }
        for cost in [1, 3]:
            point = "point" + str(cost)
            paint = "paint" + str(cost)
            for added in [point, paint]:
                result[added] = {}
                for kind in ["original", "active" + str(cost), "direct_early", "codex"]:
                    result[added][kind] = {
                        m: interval(v - methods[kind][m])
                        for m, v in methods[added].items()
                    }
        report[prior] = result
    return report


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2, allow_nan=False))
