"""Funniness votes on actual ChatGPT 3.5 headlines in an independent survey."""

import re

import numpy as np
import pandas as pd
from analyze import fit, metric


def items():
    p = pd.read_csv("plos1.csv")
    names = [k for k in p if re.fullmatch(r"(GPT|Onion)\d+", k)]
    np.random.default_rng(11506).shuffle(names)
    return names, p


def packet():
    names, p = items()
    for i, k in enumerate(names):
        print(i + 1, p[k].iloc[0])


READER = "8564754684" + "6544374461" + "5545477355" + "6744858727"


def prepare():
    names, p = items()
    mat = (
        p[names]
        .apply(pd.to_numeric, errors="coerce")
        .dropna(how="all")
        .to_numpy(dtype=float)
    )
    assert mat.shape == (217, 40)
    assert np.all(np.isfinite(mat).sum(axis=1) == 10)
    np.savez_compressed(
        "plos_counts.npz",
        writer=[k.startswith("GPT") for k in names],
        reader=[int(x) for x in READER],
        ratings=mat,
    )


def fit_weights(x, target):
    return fit(x - x.mean(axis=0), target - target.mean())


def selection(weights):
    return metric(weights, np.eye(len(weights)))


def choose(train, is_model, pred, rng):
    hist = ~is_model
    votes = [rng.permutation(v[~np.isnan(v)]) for v in train.T]
    if min(map(len, votes)) <= 8:
        return None
    out = {"codex": selection(pred[is_model]), "random": np.ones(20) / 20}
    for name, k in [("one", 1), ("three", 3), ("eight", 8), ("coarsened_eight", 8)]:
        inputs = np.array([v[:k] for v in votes])
        if name == "coarsened_eight":
            inputs = np.where(inputs < 2, 0, np.where(inputs > 4, 2, 1))
        mean = inputs.mean(axis=1)
        target = np.array([v[k:].mean() for v in votes])
        x = np.column_stack([pred, mean])
        w = fit_weights(x[hist], target[hist])
        out[name + "_combined"] = selection(x[is_model] @ w)
        out[name + "_vote"] = selection(mean[is_model])
    return out


def run():
    f = np.load("plos_counts.npz")
    y = f["ratings"]
    is_model = f["writer"]
    pred = f["reader"]
    rng = np.random.default_rng(11629)
    scores = {}
    accepted = 0
    fixed = None
    while accepted < 200:
        ids = rng.permutation(len(y))
        train, test = y[ids[:108]], y[ids[108:]][:, is_model]
        candidates = choose(train, is_model, pred, rng)
        if candidates is None:
            continue
        if fixed is None:
            fixed = (train, test)
        means = np.nanmean(test, axis=0)
        for k, w in candidates.items():
            scores.setdefault(k, []).append(w @ means)
        accepted += 1
    train, test = fixed
    weights = {}
    for _ in range(200):
        candidates = choose(train, is_model, pred, rng)
        for k, w in candidates.items():
            weights.setdefault(k, []).append(w)
    estimates = {k: np.mean(w, axis=0) for k, w in weights.items()}
    m = len(test)
    samples = rng.multinomial(m, np.full(m, 1 / m), size=5000)
    mean = (samples @ np.nan_to_num(test)) / (samples @ np.isfinite(test))
    expected = np.nanmean(test, axis=0)
    table = {}
    for k, v in scores.items():
        split = np.array(v) - scores["codex"]
        delta = estimates[k] - estimates["codex"]
        table[k] = {
            "split_mean": np.mean(v),
            "split_delta_95range": np.quantile(split, [0.025, 0.975]).tolist(),
            "fixed_mean": estimates[k] @ expected,
            "fixed_delta": delta @ expected,
            "fixed_rater_ci95": np.quantile(mean @ delta, [0.025, 0.975]).tolist(),
        }
    return table


if __name__ == "__main__":
    packet()
