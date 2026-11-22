"""Train a quantity predictor and adapt it with a few same-context responses."""

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def adjust(x, p, train, test, y):
    k = p.shape[1]
    prior = np.log(0.95 * p + 0.05 / k)
    v = x[train]

    def objective(params):
        w = params.reshape(x.shape[1], k)
        logits = prior[train] + v @ w
        loss = (
            logsumexp(logits, axis=1).sum()
            - (y * logits).sum()
            + np.dot(params, params) / 2
        )
        grad = v.T @ (softmax(logits, axis=1) - y)
        return loss, grad.ravel() + params

    sol = minimize(objective, np.zeros(x.shape[1] * k), jac=True, method="L-BFGS-B")
    assert sol.success
    return softmax(prior[test] + x[test] @ sol.x.reshape(x.shape[1], k), axis=1)


def interval(v):
    n = len(v)
    draw = np.random.default_rng(230).integers(n, size=(5000, n))
    return [v.mean(), *np.percentile(v[draw].mean(1), [2.5, 97.5])]


EYE = np.eye(3)
OLD = ["imagen_d", "muse_b", "dalle_3"]


def model_inputs(d):
    count = d["count"]
    present = d["presence"]
    # Treat the counter's open-ended bucket as "many", from the earlier tests.
    many = np.clip(count[:, -1] / np.maximum(1e-8, 1 - count[:, 0]), 0, 1)
    rule = np.column_stack([1 - present, present * (1 - many), present * many])
    hard = np.where(present < 0.5, 0, np.where(count.argmax(1) < 9, 1, 2))
    menu = d["qwen"]
    codex = d["codex"]
    raw = (menu + codex + rule) / 3
    arms = {
        "numeric": rule,
        "numeric_hard": EYE[hard],
        "qwen": menu,
        "codex": codex,
        "mix": raw,
    }
    x = np.column_stack([np.ones(len(menu)), count, menu, codex, rule])
    return x, raw, arms


def bias(forecast, labels):
    """MAP update for the three class intercepts from one or three examples."""
    offset = np.log(np.maximum(1e-8, forecast))
    b = np.zeros(3)
    for _ in range(6):
        p = softmax(offset + b, axis=1)
        hessian = np.eye(3) + np.diag(p.sum(0)) - p.T @ p
        grad = (p - labels).sum(0) + b
        step = np.linalg.solve(hessian, grad)
        b -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return b


def update(p, ids, fit_ids, labels):
    b = bias(p[fit_ids], labels[fit_ids])
    return softmax(np.log(np.maximum(1e-8, p[ids])) + b, axis=1)


def get_panel(rng, d, test):
    people = np.unique(d["workers"])
    for _ in range(10000):
        authors = rng.choice(people, 9, replace=False)
        can = np.isin(d["workers"], authors)
        if not np.any(can[test].all(1)):
            break
    else:
        raise ValueError("Unable to split workers")
    ix = (rng.random(can.shape) + can).argmax(1)
    voted = d["votes"][np.arange(len(can)), ix]
    return can, EYE[voted]


def outcomes(d, valid, ids):
    panel = valid[ids]
    votes = d["votes"][ids]
    counts = (EYE[votes] * panel[:, :, None]).sum(axis=1)
    size = panel.sum(axis=1)[:, None]
    importance = counts * (counts - 1) / np.maximum(1, size * (size - 1))
    importance *= size >= 3
    hit = importance * np.maximum(0, counts - 2) / np.maximum(1, size - 2)
    return counts / size, importance, hit


def metrics(p, desired, truth, keys, humans):
    ids = np.arange(len(p))
    guess = p.argmax(axis=1)
    vote = truth[ids, guess]
    brier = 1 + (p**2).sum(axis=1) - 2 * (truth * p).sum(axis=1)
    rewards = []
    for intent in range(3):
        rank = desired == intent
        if rank.sum() == 5:
            score = p[rank, intent]
            weight = score == score.max()
            rewards.append(truth[rank, intent][weight].mean())
    return np.array(
        [
            vote.mean(),
            brier.mean(),
            np.mean(rewards),
            keys[ids, guess].mean(),
            keys.sum(1).mean(),
            humans.sum(1).mean(),
        ]
    )


def run(d, generator, repeats):
    x, p, raw = model_inputs(d)
    family = d["family"]
    test = d["generator"] == generator
    data_ids = np.arange(len(family))
    history = np.isin(d["generator"], OLD) & ~test
    rng = np.random.default_rng(9557)
    scores = defaultdict(lambda: defaultdict(list))
    for _ in range(repeats):
        valid, votes = get_panel(rng, d, test)
        source = history & valid.any(axis=1)
        for f in np.unique(family):
            t = np.where(test & (family == f))[0]
            assert len(t) >= 10
            pool = rng.permutation(np.where(source & (family != f))[0])
            assert len(pool) >= 128
            forecasts = raw.copy()
            labels = {
                "human": votes,
                "auto": p,
                "numeric": raw["numeric"],
                "codex": d["codex"],
            }
            for size in (32, 128):
                sel = pool[:size]
                for name, y in labels.items():
                    forecasts[f"{name}{size}"] = adjust(x, p, sel, data_ids, y[sel])
            # Stronger incumbent with a bank of previously labeled images from this context.
            matched = np.flatnonzero(source)
            forecasts["history"] = adjust(x, p, matched, data_ids, votes[matched])
            local_history = np.flatnonzero(source & (family == f))
            if len(local_history):
                forecasts["history_local"] = update(
                    forecasts["human128"], data_ids, local_history, votes
                )
            else:
                forecasts["history_local"] = forecasts["history"]
            # Query other amounts of the same object's rendered scenes. Never
            # use a vote for any image of this held-out prompt in the update.
            for intent in range(3):
                ids = t[d["target"][t] == intent]
                available = t[(d["target"][t] != intent) & valid[t].any(1)]
                reviewed = rng.permutation(available)[:3]
                for start in ["human128", "history_local"]:
                    value = forecasts[start]
                    for n in [1, 3]:
                        for name, label in [("vote", votes), ("auto", raw["numeric"])]:
                            key = f"{start}_{name}{n}"
                            if key not in forecasts:
                                forecasts[key] = value.copy()
                            forecasts[key][ids] = update(
                                value, ids, reviewed[:n], label
                            )
            outcomes_f = outcomes(d, ~valid, t)
            for name, allvals in forecasts.items():
                scores[name][f].append(metrics(allvals[t], d["target"][t], *outcomes_f))
    return {
        k: np.stack([np.mean(rows[f], axis=0) for f in sorted(rows)])
        for k, rows in scores.items()
    }


def aggregate(models):
    cols = ["rater", "brier", "best5", "key_match", "coverage", "human_key"]
    summary = {}
    for name, families in models.items():
        vals = families.mean(axis=0)
        vals[[3, 5]] /= vals[4]
        summary[name] = dict(zip(cols, vals))
    pairs = [
        (f"human{n}", ctrl)
        for n in [32, 128]
        for ctrl in [
            f"auto{n}",
            f"codex{n}",
            f"numeric{n}",
            "numeric",
            "numeric_hard",
            "mix",
        ]
    ]
    for start in ["human128", "history_local"]:
        for n in [1, 3]:
            label = f"{start}_vote{n}"
            pairs.extend([(label, start), (label, f"{start}_auto{n}")])
    changes = {}
    nfam = len(models["qwen"])
    draws = np.random.default_rng(7409).integers(nfam, size=(5000, nfam))
    for a, b in pairs:
        v = (models[a] - models[b])[:, :3]
        bnd = np.percentile(v[draws].mean(1), [2.5, 97.5], axis=0)
        changes[f"{a} vs {b}"] = dict(zip(cols, np.vstack([v.mean(0), bnd]).T.tolist()))
    return {"estimates": summary, "changes": changes}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data")
    ap.add_argument("test", nargs="+")
    ap.add_argument("--draws", type=int, default=16)
    opt = ap.parse_args()
    with np.load(opt.data) as file:
        d = dict(file)
    models = {k: run(d, k, opt.draws) for k in opt.test}
    if len(models) > 1:
        models["average"] = {
            m: np.mean([v[m] for v in models.values()], axis=0)
            for m in models[opt.test[0]]
        }
    print(json.dumps({k: aggregate(r) for k, r in models.items()}, indent=2))
