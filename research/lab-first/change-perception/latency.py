"""Exploratory: does timing from a 5s trial help beyond its pass/fail bit?

Use every attempt, including failures. For calibration fit a same-scene adjustment
on the first cohort's training scenes using disjoint support and outcome viewers.
"""

from itertools import combinations
import json
import numpy as np
from analyze import (
    read,
    scope,
    matrices,
    columns,
    nsplit,
    predict,
    bootmean,
    bootweights,
    pack,
    score,
)
from checks import feat


def test(src, act, t, cap=5, k=3):
    g = scope(read("S"), "immediate").copy()
    codes = sorted(g.code.unique())
    early = g[g.cohort == 1]
    x = columns(feat().loc[codes])["full"]
    scenarios = []
    mu = []
    for name in codes:
        rows = early[early.code == name]
        target = (rows.ok & rows[act].le(t)).to_numpy().astype(float)
        if src == "pass":
            feature = (rows.ok & rows.click.le(cap)).to_numpy().astype(float)
        elif src == "speed":
            feature = np.where(rows.ok, (1 - rows.click.to_numpy() / cap).clip(0, 1), 0)
        elif src == "press":
            feature = rows.key.le(2).to_numpy().astype(float)
        else:
            raise ValueError(src)
        # Every unordered group of three is equally likely to provide the timing.
        values = []
        for ix in combinations(range(len(rows)), k):
            values.append([feature[list(ix)].mean(), np.delete(target, ix).mean()])
        scenarios.append(np.array(values))
        mu.append([feature.mean(), target.mean()])
    mu = np.array(mu)

    def forecast(tr, te):
        return np.stack(
            [predict(x[tr], mu[tr, c], x[te], (0, 1)) for c in range(2)], -1
        )

    base = np.zeros((len(codes), 1))
    pred = np.zeros((len(codes), max(map(len, scenarios))))
    prob = np.zeros_like(pred)
    fold = np.zeros(len(codes))
    for fid, (tr, te) in enumerate(nsplit(len(codes))):
        fold[te] = fid
        pairs = forecast(tr, te)
        base[te, 0] = pairs[:, 1]
        inner = np.zeros((len(tr), 2))
        for a, b in nsplit(len(tr), 4):
            inner[b] = forecast(tr[a], tr[b])
        cov = 0.0
        var = 0.0
        for idx, guess in zip(tr, inner):
            residuals = scenarios[idx] - guess
            cov += np.prod(residuals, axis=1).mean()
            var += np.mean(residuals[:, 0] ** 2)
        slope = max(0, cov / max(var, 1e-10))
        for idx, guess in zip(te, pairs):
            values = scenarios[idx][:, 0]
            n = len(values)
            pred[idx, :n] = np.clip(guess[1] + slope * (values - guess[0]), 0, 1)
            prob[idx, :n] = 1 / n
    i, j = np.where(np.triu(fold[:, None] == fold[None, :], 1))
    _, ev = matrices(g, "immediate", act, t, codes)
    rate = bootmean(*ev)
    wt = bootweights(len(codes))
    raw = score(base, np.ones_like(base), rate, wt, i, j)
    more = score(pred, prob, rate, wt, i, j)
    return dict(
        brier=float(more[0][0]),
        choice=float(more[1][0]),
        brier_improvement=pack(raw[0] - more[0]),
        choice_gain=pack(more[1] - raw[1]),
    ), more


if __name__ == "__main__":
    out = {}
    for act, t in [("key", 2), ("click", 2), ("click", 3)]:
        report = {}
        raw = {}
        for cap in (3, 5):
            for s in ("pass", "speed"):
                name = f"{s}_{cap}"
                report[name], raw[s] = test(s, act, t, cap)
            report[f"speed_over_pass_{cap}"] = dict(
                brier_improvement=pack(raw["pass"][0] - raw["speed"][0]),
                choice_gain=pack(raw["speed"][1] - raw["pass"][1]),
            )
        report["uncorroborated_press_at_2"], _ = test("press", act, t)
        out[f"{act}_{t}"] = report
    print(json.dumps(out, indent=2, allow_nan=False))
