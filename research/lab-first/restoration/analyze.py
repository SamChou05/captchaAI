"""Test the value of one implicit preference after a human-trained SR evaluator."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import ROOT, A, B, load


def fit(x, y, n):
    # Logistic loss, one unit of weight per source, shared penalty 1.
    scale = np.sqrt((x * x).mean(0)).clip(1e-6)
    z = x / scale
    w = np.zeros((x.shape[1],))
    penalty = len(z) / n
    for _ in range(15):
        est = expit(z @ w)
        grad = z.T @ (est - y) + penalty * w
        h = z.T @ (z * (est * (1 - est))[:, None]) + penalty * np.eye(z.shape[1])
        step = np.linalg.solve(h, grad)
        w -= step
        if abs(step).max() < 1e-8:
            break
    return w / scale


def scores(p, target):
    choose = np.sign(p - 0.5)
    return np.stack([0.5 + choose * (target - 0.5), p**2 + (1 - 2 * p) * target], -1)


def evaluate(fold, x, y, count=None):
    prob = np.zeros(y.shape)
    for j in range(5):
        ids = np.flatnonzero(fold != j)
        test = fold == j
        if count is not None:
            ids = np.repeat(ids, count[ids])
        w = fit(x[ids].reshape(-1, x.shape[-1]), y[ids].ravel(), len(ids))
        prob[test] = expit(x[test] @ w)
    return scores(prob, y).mean(axis=-2)


def assisted(d):
    v = d["votes"]
    # Input vote from one rater; score against each of the *other* two.
    target = 0.5 + 0.25 * (v.sum(-1, keepdims=True) - v)
    assert np.all((target >= 0) & (target <= 1))
    raw = d["feat"]
    x = np.broadcast_to(raw[:, :, None, :], (*v.shape, raw.shape[-1]))
    z = np.broadcast_to(d["priv"][:, :, None, :], (*v.shape, d["priv"].shape[-1]))
    cols = {
        "specialist": x[..., :1],
        "fusion": x,
        "reference_fusion": z,
        "vote": v[..., None],
    }
    for k in ["specialist", "fusion", "reference_fusion"]:
        cols[k + "_vote"] = np.concatenate([cols[k], v[..., None]], axis=-1)
    return {name: evaluate(d["fold"], x, target) for name, x in cols.items()}


def interval(v):
    assert len(v)
    rng = np.random.default_rng(56963)
    samples = rng.integers(len(v), size=(4000, len(v)))
    delta = v[samples].mean(1)
    return np.stack(
        [v.mean(0), *np.quantile(delta, [0.025, 0.975], axis=0)], axis=-1
    ).tolist()


def report(scores_, best, good, comparisons):
    vals = {}
    for k, r in scores_.items():
        selected = r[best].reshape(200, -1, 2)
        vals[k] = selected.mean(1)[good]
    output = {k: v.mean(0).tolist() for k, v in vals.items()}
    ci = {
        a + " to " + b: interval((vals[b] - vals[a]) * [100, -1])
        for a, b in comparisons
    }
    return {"groups": int(good.sum()), "scores": output, "changes": ci}


def transfer(d):
    # Simulate one randomly selected original rater's answer in each training
    # group. Train on other images; no extra label on target group at prediction.
    rng = np.random.default_rng(947)
    draws = 100
    X = d["feat"]
    v = d["votes"]
    avg = 0.5 + 0.5 * v.mean(axis=-1)
    store = defaultdict(lambda: np.zeros((200, 6, 2)))
    for f in range(5):
        test = d["fold"] == f
        pool = np.flatnonzero(~test)
        for _ in range(draws):
            inds = rng.choice(pool, 64, replace=False)
            voter = rng.integers(3, size=64)
            pairs = rng.integers(6, size=64)
            for n in [16, 64]:
                group = inds[:n]
                p = pairs[:n]
                who = voter[:n]
                x = X[group, p]
                y = 0.5 + 0.5 * v[group, p, who]

                def score(name, features, targets, n=n, test=test):
                    w = fit(features, targets, n)
                    estimated = expit(X[test] @ w)
                    store[name + str(n)][test] += scores(estimated, avg[test]) / draws

                score("pair", x, y)
                score("pseudo", x, 0.5 + 0.5 * np.sign(x[:, 0]))
                if n != 64:
                    continue
                best = np.argmax(d["best"][group], axis=1)
                score("top_pair", X[group, best], 0.5 + 0.5 * v[group, best, who])
                rank = d["ranks"][group, who]
                winner = np.argmin(rank + rng.uniform(0, 0.01, rank.shape), axis=1)
                includes = (A == winner[:, None]) | (B == winner[:, None])
                assert includes.sum() == 3 * n
                score(
                    "choose_best",
                    X[group][includes],
                    (A == winner[:, None])[includes].astype(float),
                )
                score(
                    "complete_rank",
                    X[group].reshape(-1, X.shape[-1]),
                    0.5 + 0.5 * v[group, :, who].ravel(),
                )
    return store


def triage(d, measures):
    out = {}
    gap = np.abs(d["feat"][d["best"], 0])
    take = np.zeros(200, dtype=bool)
    take[np.argsort(gap, kind="stable")[:50]] = True
    for before, after in [("specialist", "vote"), ("fusion", "fusion_vote")]:
        x, y = [measures[k][d["best"], 0] for k in (before, after)]
        new = np.where(take, y, x)
        random = 0.25 * y + 0.75 * x
        # Batch policy always spends 50 votes, including in bootstrap replicates.
        ix = np.random.default_rng(518).integers(len(x), size=(4000, len(x)))
        delta = (y - x)[ix]
        which = np.argsort(gap[ix], axis=1, kind="stable")[:, :50]
        gain = np.take_along_axis(delta, which, axis=1).sum(1) / len(x)
        estimate = float((new - x).mean())
        interval_base = [100 * estimate, *np.quantile(100 * gain, [0.025, 0.975])]
        rand_gain = delta.mean(1) * 0.25
        interval_random = [
            100 * float((new - random).mean()),
            *np.quantile(100 * (gain - rand_gain), [0.025, 0.975]),
        ]
        out[before] = {
            "base": x.mean(),
            "selective": new.mean(),
            "random": random.mean(),
            "selective_on_queried": [(s[take]).mean() for s in (x, y)],
            "gain_vs_base": interval_base,
            "gain_vs_random": interval_random,
        }
    return out


def run():
    d = load()
    measured = assisted(d)
    trans = transfer(d)
    allrows = np.ones(200, bool)
    allpairs = np.ones(d["best"].shape, bool)
    checks = [
        ("specialist", "vote"),
        ("specialist", "specialist_vote"),
        ("specialist", "fusion"),
        ("fusion", "fusion_vote"),
        ("reference_fusion", "reference_fusion_vote"),
    ]
    report1 = {}
    for name, take, valid in [
        ("top2", d["best"], allrows),
        ("all_pairs", allpairs, allrows),
        ("top2_without_gt", d["best"], ~d["pristine"]),
    ]:
        report1[name] = report(measured, take, valid, checks)
    trans.update({s: measured[s] for s in ("specialist", "fusion")})
    comparisons = [
        ("specialist", "pair64"),
        ("pseudo64", "pair64"),
        ("pair64", "choose_best64"),
        ("pair64", "complete_rank64"),
        ("specialist", "complete_rank64"),
        ("specialist", "top_pair64"),
    ]
    transfer_r = {
        s: report(trans, m, allrows, comparisons)
        for s, m in [("top2", d["best"]), ("all_pairs", allpairs)]
    }
    stats = {
        "score_order": ["agreement", "brier"],
        "changes": ["agreement_gain_pp", "brier_reduction"],
        "archive_pairwise_aggregate_agreement": d["agreement"].mean(),
        "assisted": report1,
        "triage": triage(d, measured),
        "cold_transfer": transfer_r,
    }
    (ROOT / "results.json").write_text(json.dumps(stats, indent=2) + "\n")
    for name in report1:
        print(
            name,
            report1[name]["groups"],
            {k: round(v[0], 4) for k, v in report1[name]["scores"].items()},
        )
    print(
        "transfer", {k: round(v[0], 4) for k, v in transfer_r["top2"]["scores"].items()}
    )


if __name__ == "__main__":
    run()
