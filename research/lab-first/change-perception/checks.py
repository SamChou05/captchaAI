"""Post-primary stress tests for alternative visual priors and direct timing choices."""

import json
import numpy as np
import pandas as pd
from analyze import (
    read,
    scope,
    matrices,
    columns,
    nsplit,
    predict,
    bootmean,
    bootweights,
    score,
    pack,
    win,
    distribution,
)


def feat():
    f = pd.read_json("features.jsonl", lines=True).set_index("code")
    scores = []
    for source in "SR":
        scores.append(
            pd.read_csv(
                f"blind/{source}/answers.csv", header=None, names=["code", "codex"]
            )
        )
    return f.join(pd.concat(scores).set_index("code"), validate="one_to_one")


def better_priors(d, f, sub, act, t):
    """Train on every onset in an alternate visual predictor, then estimate benefit of taps."""
    k = 3
    names = sorted(scope(d, sub).code.unique())
    ((y, _), (ev, groups)) = matrices(d, sub, act, t, names)
    mu = np.nanmean(y, 0)
    n = np.isfinite(y).sum(0)
    var = np.nanvar(y, 0, ddof=1)
    yes = np.nansum(y, 0)
    prob = distribution(n, yes, k)
    variants = columns(f.loc[names])
    if sub == "immediate":
        revised = d.assign(align=d[act] - d.onset + 0.32)
        ((aligned, _), _) = matrices(revised, "all", "align", t, names)
        new_y = np.nanmean(aligned, 0)
    else:
        new_y = mu
    priors = ["dino", "codex", "saliency", "full", "average", "pooled"]

    def forecast(tr, te):
        preds = [
            predict(variants[model][tr], mu[tr], variants[model][te], (0, 1))
            for model in priors[:4]
        ]
        pooled = predict(variants["full"][tr], new_y[tr], variants["full"][te], (0, 1))
        return np.stack(
            preds
            + [
                np.mean(preds, axis=0),
                np.clip(pooled + (mu[tr] - new_y[tr]).mean(), 0, 1),
            ],
            -1,
        )

    rate = bootmean(ev, groups)
    wt = bootweights(len(names))
    # Tune model selection on training photos only, using held-out residual errors in inner folds.
    a = np.zeros((len(mu), len(priors) + 1))
    w = np.zeros_like(a)
    folds = np.zeros(len(mu))
    for fid, (tr, te) in enumerate(nsplit(len(mu))):
        folds[te] = fid
        p = forecast(tr, te)
        inner = np.zeros((len(tr), len(priors)))
        for u, v in nsplit(len(tr), 4):
            inner[v] = forecast(tr[u], tr[v])
        err = np.mean((inner - mu[tr, None]) ** 2, 0)
        best = err.argmin()
        v = np.maximum(0, err - np.mean(var[tr] / n[tr]))
        weight = v / (v + var[tr].mean() / k)
        a[te] = np.column_stack([p, p[:, best]])
        w[te] = np.append(weight, weight[best])
    i, j = np.where(np.triu(folds[:, None] == folds[None, :], 1))
    out = {}
    for m, model in enumerate(priors + ["selected"]):
        p0 = a[:, m, None]
        base = score(p0, np.ones_like(p0), rate, wt, i, j)
        p1 = p0 * (1 - w[:, m, None]) + w[:, m, None] * np.arange(4)[None, :] / k
        aug = score(p1, prob, rate, wt, i, j)
        out[model] = dict(
            brier=float(base[0][0]),
            choice=float(base[1][0]),
            brier_improvement=pack(base[0] - aug[0]),
            choice_gain=pack(aug[1] - base[1]),
        )
    return out


def plain_schedule(d, act, t):
    names = sorted(d.code.unique())
    mats = [matrices(d, s, act, t, names) for s in ["immediate", "second"]]
    ((x, _), (yt, g)), ((y, _), (yu, h)) = mats
    xa, xb = [distribution(np.isfinite(v).sum(0), np.nansum(v, 0), 3) for v in (x, y)]
    choose = (
        win(np.arange(4)[:, None] - np.arange(4)[None, :])[None]
        * xa[:, :, None]
        * xb[:, None, :]
    ).sum((1, 2))
    a = bootmean(yt, g)
    b = bootmean(yu, h)
    wt = bootweights(len(names))
    us = ((a * choose + b * (1 - choose)) * wt).sum(1) / wt.sum(1)
    gain = us - (a * wt).sum(1) / wt.sum(1)
    return dict(
        three_each_choice=float(us[0]),
        vs_immediate=pack(gain),
        correlation=float(
            np.corrcoef(np.nanmean(x, 0) - np.nanmean(y, 0), a[0] - b[0])[0, 1]
        ),
    )


if __name__ == "__main__":
    f = feat()
    out = dict(priors={}, plain_schedule={})
    for act, t in [("key", 2), ("click", 2), ("click", 3)]:
        d = read("S")
        out["priors"][f"S_{act}{t}"] = better_priors(d, f, "immediate", act, t)
        out["plain_schedule"][f"{act}{t}"] = plain_schedule(d, act, t)
    d = read("R")
    for t in [10, 30]:
        out["priors"][f"R_click{t}"] = better_priors(d, f, "all", "click", t)
    from analyze import test

    out["reverse"] = {}
    d = read("S")
    d = d.assign(cohort=3 - d.cohort)
    for act, t in [("key", 2), ("click", 2), ("click", 3)]:
        result = test(d, f, "immediate", act, t)
        out["reverse"][f"{act}{t}"] = dict(
            full=result["models"]["full"], extra=result["extra"]["3"]
        )
    print(json.dumps(out, indent=2, allow_nan=False))
