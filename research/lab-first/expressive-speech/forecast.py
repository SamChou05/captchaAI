"""Predict whether an independent listener will hear the requested style on a new text."""

import json, sys
import numpy as np
from study import (
    solve_study,
    SEED,
    DRAWS,
    pooled,
    requested,
    fit,
    teachers,
    boot_data,
    interval,
)


def forecasts(d):
    _, out, _ = solve_study(d)
    v, _ = pooled(d)
    raw = teachers(d)
    p = np.column_stack(
        [requested(x, d) for name, x in raw.items() if name != "ensemble"]
    )
    k = p @ p.T
    meta = np.column_stack(
        [np.eye(4)[d["intent"]], np.eye(4)[d["degree"]], np.eye(2)[d["template"] - 1]]
    )
    name = "audio/single"
    for label in ["average_label", "meta_only", "calibrated_scores", "meta_scores"]:
        out[label] = np.zeros_like(out[name])
    out["fixed_quarter"] = np.full((1, len(v)), 0.25)
    out["softened"] = 0.5 * (out["ensemble"] + 0.25)
    meta_kernel = meta @ meta.T / 3
    scoremeta = k + meta_kernel
    rng = np.random.default_rng(SEED)
    for s in np.unique(d["sentence"]):
        train = np.flatnonzero(d["sentence"] != s)
        test = np.flatnonzero(d["sentence"] == s)
        for rep in range(DRAWS):
            tr = rng.choice(train, 128, replace=False)
            ys = (rng.random((len(tr), 1)) > v[tr].cumsum(1)).sum(1)
            y = (ys == d["intent"][tr]).astype(float)
            out["average_label"][rep, test] = y.mean()
            for label, K in [
                ("meta_only", meta_kernel),
                ("calibrated_scores", k),
                ("meta_scores", scoremeta),
            ]:
                out[label][rep, test] = fit(K, tr, test, y)
    for k in ["voiceclap", "fixed_first", "fixed_extreme", "random", "neutral"]:
        out.pop(k, None)
    return {k: np.clip(x, 0, 1) for k, x in out.items()}


def retain(d, x):
    # Uniformly choose among ties at the boundary, retain half by text and target.
    w = np.zeros_like(x)
    for s in np.unique(d["sentence"]):
        for label in range(4):
            subset = (s == d["sentence"]) & (label == d["intent"])
            n = subset.sum() // 2
            y = x[:, subset]
            t = np.partition(y, -n, axis=1)[:, [-n]]
            tie = y == t
            ok = y > t
            share = (n - ok.sum(1, keepdims=True)) / tie.sum(1, keepdims=True)
            w[:, subset] = ok + tie * share
    return w.mean(0)


def run(d):
    y, mass = boot_data(d)
    vals = forecasts(d)
    den = mass.sum(1)
    totals = mass * y
    pts = {}
    for name, q in vals.items():
        brier = ((mass @ np.square(q).mean(0)) + (totals @ (1 - 2 * q.mean(0)))) / den
        w = retain(d, q)
        retention = totals @ w / (0.5 * den)
        pts[name] = (brier, retention)
    result = dict(scores={k: [x[0], y[0]] for k, (x, y) in pts.items()})
    for primary in ["audio/single", "meta_scores", "goal/single"]:
        err, keep = pts[primary]
        result[primary] = {
            k: dict(brier=interval(x - err), selection=interval(keep - y))
            for k, (x, y) in pts.items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(run(dict(np.load(sys.argv[1]))), indent=2, allow_nan=False))
