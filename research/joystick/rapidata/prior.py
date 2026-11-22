"""Nested scene-held-out priors, learned from the original full-clip judgments."""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path.cwd() / "ranking"
FOLDS = 5
NAMES = ["global", "command", "matchup", "flow_linear", "flow_command", "flow_boost"]


def categorical(rows):
    return (np.asarray(rows)[:, None] == np.unique(rows)).astype(float)


def interaction(x, y):
    return (x[:, :, None] * y[:, None, :]).reshape(len(x), -1)


def data():
    records = json.loads((ROOT / "pairs.json").read_text())
    features = {
        s["id"]: np.array(s["x"]) for s in map(json.loads, (ROOT / "flow.jsonl").open())
    }
    assert len(features) == 945
    vids = json.loads((ROOT / "clips.json").read_text())
    assert len({v["sha256"] for v in vids}) == len(vids)
    a, b = [np.array([features[r[f"id{i}"]] for r in records]) for i in (1, 2)]
    group = np.array([r["scene"] for r in records])
    act = categorical([r["action"] for r in records])
    models = np.unique([r[f"model{i}"] for i in (1, 2) for r in records])
    one, two = [
        np.array([models == r[f"model{i}"] for r in records]).astype(float)
        for i in (1, 2)
    ]
    identity = one - two
    pairid = categorical(
        [" | ".join(sorted((r["model1"], r["model2"]))) for r in records]
    )
    side = np.array([1 if r["model1"] < r["model2"] else -1 for r in records])
    pairid *= side[:, None]
    n = np.array([len(r["votes"]) for r in records])
    count = np.array([r["votes"].count("A") for r in records])
    y = count / n
    srcs = np.random.default_rng(91820).permutation(np.unique(group))
    folds = np.array([list(srcs).index(v) % FOLDS for v in group])
    return {
        "group": group,
        "act": act,
        "ids": identity,
        "pair": pairid,
        "diff": a - b,
        "average": (a + b) / 2,
        "y": y,
        "n": n,
        "count": count,
        "folds": folds,
        "raw": records,
    }


def matrices(d, train):
    ids, act, pair, delta = d["ids"], d["act"], d["pair"], d["diff"]
    command = np.column_stack([ids, interaction(ids, act)])
    matchup = np.column_stack([command, pair, interaction(pair, act)])
    # Normalize differences without centering to retain antisymmetry.
    z = delta / (np.sqrt(np.mean(delta[train] ** 2, axis=0)) + 0.001)
    z = z.clip(-5, 5)
    flow = np.column_stack([command, z * 0.4])
    fc = np.column_stack([flow, interaction(z, act) * 0.25])
    return [ids, command, matchup, flow, fc]


def coefficients(x, y, train, alpha, options=None):
    a = x[train]

    # Fractional labels, equal weight per matchup; ridge on summed logistic loss.
    def obj(w):
        z = a @ w
        value = (np.logaddexp(0, z) - z * y).sum() + alpha / 2 * (w @ w)
        return value, a.T @ (expit(z) - y) + alpha * w

    fit = minimize(
        obj, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options=options
    )
    return fit.x


def bt(x, y, train, alpha):
    beta = coefficients(x, y, train, alpha, options={"maxiter": 120, "ftol": 1e-9})
    return expit(x @ beta)


def train_models(d, exclude):
    train = ~np.isin(d["folds"], exclude)
    y = d["y"][train]
    pred = [
        bt(x, y, train, alpha) for x, alpha in zip(matrices(d, train), [1, 2, 4, 2, 4])
    ]
    sym = np.column_stack([d["average"], d["act"]])
    anti = np.column_stack([d["diff"], d["ids"]])
    x = np.column_stack([sym, anti])
    rev = np.column_stack([sym, -anti])
    model = HistGradientBoostingRegressor(
        max_iter=96,
        max_leaf_nodes=8,
        max_bins=64,
        l2_regularization=2,
        random_state=331,
    )
    model.fit(np.vstack([x[train], rev[train]]), np.r_[y, 1 - y])
    q = (1 + model.predict(x) - model.predict(rev)) / 2
    pred.append(q.clip(0.001, 0.999))
    return np.stack(pred, axis=1)


def stack(pred, y):
    dim = pred.shape[1]
    weights = minimize(
        lambda w: np.mean((pred @ w - y) ** 2),
        np.full(dim, 1 / dim),
        method="SLSQP",
        bounds=[(0, 1)] * dim,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"ftol": 1e-10},
    )
    assert weights.success
    return weights.x


def main():
    d = data()
    folds = d["folds"]
    outer = np.full((len(folds), len(NAMES)), np.nan)
    inner = np.full((FOLDS, len(folds), len(NAMES)), np.nan)
    for i in range(FOLDS):
        s = train_models(d, [i])
        outer[folds == i] = s[folds == i]
    for i, j in itertools.combinations(range(FOLDS), 2):
        pred = train_models(d, [i, j])
        inner[i, folds == j] = pred[folds == j]
        inner[j, folds == i] = pred[folds == i]
    weights = np.stack(
        [stack(inner[i, folds != i], d["y"][folds != i]) for i in range(FOLDS)]
    )
    prior = (outer * weights[folds]).sum(1)
    inner_prior = (inner * weights[:, None, :]).sum(2)
    np.savez(
        ROOT / "priors.npz",
        models=NAMES,
        outer=outer,
        inner=inner,
        weights=weights,
        prior=prior,
        inner_prior=inner_prior,
        folds=folds,
        scene=d["group"],
    )
    print("Stack", weights.mean(0))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
