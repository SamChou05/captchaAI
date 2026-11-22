"""Forecast difficulty on new boards from solver features and disjoint human probes."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from policy import records

SEED = 871


def make(recorded=False):
    control = json.loads(Path("controls.json").read_text())
    data = defaultdict(lambda: defaultdict(list))
    for r in records():
        data[r["room"]][r["source"]].append(r)
    X = []
    resp = defaultdict(list)
    rooms = sorted(control)
    for room in rooms:
        group = data[room]
        base = []
        held = {}
        for name in ("ssup", "prior"):
            row = sorted(group[name], key=lambda r: r["person"])
            split = len(row) // 2
            if name == "prior":
                bank = row[:split]
            observed = [
                r["pass1"] if recorded else r["outcome"] == 1 for r in row[:split]
            ]
            base.append(np.mean(observed))
            held[name] = row[split:]
        T = np.array([v["tool"] for v in bank])
        P = np.array([[v["x"], v["y"]] for v in bank])
        Y = np.array([v["outcome"] == 1 for v in bank], float)
        held["human"] = sorted(group["human"], key=lambda r: r["person"])
        if control[room]["stage"] == "Validation":
            assert [r["person"] for r in held["human"]] == list(range(50))
        for src, vals in held.items():
            tools = np.array([v["tool"] for v in vals])
            same = (tools[:, None] == T[None, :]).astype(float)
            pos = np.array([[v["x"], v["y"]] for v in vals])
            default = np.divide(
                same @ Y,
                same.sum(1),
                out=np.full(len(vals), Y.mean()),
                where=same.sum(1) > 0,
            )
            weights = same * np.exp(-cdist(pos, P, "sqeuclidean") / (2 * 45**2))
            local = (weights @ Y + default) / (1 + weights.sum(1))
            y = np.array([v["outcome"] == 1 for v in vals], float)
            # Passing bit is always based on actual simulator outcome at the archived point.
            resp[src].append(np.column_stack((y, local, default)))
        base.extend((control[room]["dqn"], np.mean(control[room]["guessing"])))
        X.append(base)
    train = np.array([control[r]["stage"] == "Original" for r in rooms])
    return np.array(X), resp, train, np.array(rooms)


def parameters(X, R, source, cols, k, train):
    # exact ridge normal equations for a randomly drawn k-point panel: add the
    # within-board covariance of sample mean and its covariance with the disjoint target.
    ntrain = train.sum()
    p = len(cols)
    base = np.column_stack([np.ones(len(X)), X])
    human = [v[:, 0] for v in R["human"]]
    means = np.array([v.mean() for v in human])
    obs = [r[:, cols] for r in R[source]]
    aug = np.column_stack([base, np.array([a.mean(0) for a in obs])])
    gram = aug[train].T @ aug[train]
    rhs = aug[train].T @ means[train]
    if p:
        for i in np.flatnonzero(train):
            a = obs[i] - obs[i].mean(0)
            n = len(a)
            gram[-p:, -p:] += (a.T @ a / n) * (n - k) / (k * (n - 1))
            if source == "human":
                rhs[-p:] -= a.T @ (human[i] - means[i]) / (n * (n - 1))
    var = np.diag(gram) / ntrain - (gram[0] / ntrain) ** 2
    beta = np.linalg.solve(gram + np.diag(2 * var), rhs)
    return base[~train] @ beta[: base.shape[1]], beta[base.shape[1] :]


def draws(R, train, k, seed, nsamples):
    rng = np.random.default_rng(seed)
    panel = {}
    truth = []
    ids = np.argsort(rng.random((nsamples, 50)), axis=1)[:, :k]
    for source in ("human", "ssup", "prior"):
        values = []
        for i in np.flatnonzero(~train):
            a = R[source][i]
            if source == "human":
                take = ids
                truth.append((a[:, 0].sum() - a[take, 0].sum(1)) / (50 - k))
            else:
                take = np.argpartition(rng.random((nsamples, len(a))), k - 1, axis=1)[
                    :, :k
                ]
            values.append(a[take].mean(1))
        panel[source] = np.stack(values, 1)
    return np.array(truth).T, panel


def chosen(p, y):
    # top-half cutoff, split ties
    lim = np.sort(p, axis=-1)[..., -5, None]
    best = p > lim
    ties = p == lim
    keep = best + (5 - best.sum(-1, keepdims=True)) * ties / ties.sum(-1, keepdims=True)
    return (keep * y).sum(-1) / 5


def budgets(X, R, train, rooms, k, boots):
    y, sampled = draws(R, train, k, SEED, 4096)
    preds = {}
    for label, src, cols in [
        ("model", "ssup", []),
        ("human_bit", "human", [0]),
        ("human_point", "human", [0, 1]),
        ("human_tool", "human", [2]),
        ("human_soft", "human", [1]),
        ("sim_prior", "prior", [0, 1]),
        ("sim_ssup", "ssup", [0, 1]),
    ]:
        base, b = parameters(X, R, src, cols, k, train)
        values = base + sampled[src][:, :, cols] @ b
        preds[label] = values.clip(0, 1)
    preds["raw_ssup"] = np.broadcast_to(X[~train, 0], y.shape)
    preds["human_raw"] = sampled["human"][:, :, 0]
    preds["mean"] = np.full_like(
        y, np.mean([a[:, 0].mean() for i, a in enumerate(R["human"]) if train[i]])
    )
    scores = {}
    errors = {}
    stability = {}
    for label, p in preds.items():
        e = (p - y) ** 2
        brier = p**2 + (1 - 2 * p) * y
        scores[label] = {
            "brier": brier.mean(),
            "rmse": np.sqrt(e.mean()),
            "selected": chosen(p, y).mean(),
            "expected_by_level": p.mean(0).tolist(),
            "per_level_brier": brier.mean(0).tolist(),
        }
        errors[label] = brier.mean(0)[boots].mean(1)
        if label in ("model", "human_point", "human_bit", "sim_prior", "sim_ssup"):
            # bootstrap boards and re-select best five. 256 common people panels in each replicate.
            select = []
            for first in range(0, len(boots), 64):
                ids = boots[first : first + 64]
                select.extend(chosen(p[:256, ids], y[:256, ids]).mean(0))
            stability[label] = np.array(select)
    for label, compare in [
        ("human_bit", "model"),
        ("human_point", "model"),
        ("human_point", "human_bit"),
        ("human_point", "sim_ssup"),
        ("human_point", "sim_prior"),
    ]:
        metrics = {}
        for metric, rep in [("brier", errors), ("selected", stability)]:
            metrics[metric] = [
                scores[label][metric] - scores[compare][metric],
                *np.quantile(rep[label] - rep[compare], [0.025, 0.975]),
            ]
        scores[label + "_vs_" + compare] = metrics
    return scores


def run():
    boot = np.random.default_rng(510).integers(0, 10, (1000, 10))
    result = {}
    for flag, name in [(False, "replayed"), (True, "recorded")]:
        X, R, train, rooms = make(flag)
        result[name] = {k: budgets(X, R, train, rooms, k, boot) for k in [1, 3, 10]}
    result["rooms"] = list(rooms[~train])
    result["human_rate"] = [
        v[:, 0].mean() for i, v in enumerate(R["human"]) if not train[i]
    ]
    return result


if __name__ == "__main__":
    Path("difficulty.json").write_text(json.dumps(run(), indent=2, allow_nan=False))
