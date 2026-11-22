"""Estimate donor weight on other prompts via unbiased squared-error decomposition."""

import json
from pathlib import Path

import numpy as np

from tree import calibrate, cold, counts, frequencies, raw, root, tree


def estimate(donors, users):
    p = calibrate(donors)
    q, target = frequencies(donors), frequencies(users)
    n = donors.sum(axis=1)[:, None]
    # Unbiased variance of one donor click in each category.
    var = q * (1 - q) * n / (n - 1)
    signal = np.empty(10)
    noise = np.empty(10)
    for i in range(10):
        inner = calibrate(donors, exclude=i)
        keep = np.arange(10) != i
        signal[i] = max(0, ((inner - q) ** 2 - var / n)[keep].sum())
        noise[i] = var[keep].sum()
    res = {}
    index = np.random.default_rng(321).integers(10, size=(10000, 10))
    baseline = (p**2 - 2 * p * target + target).sum(axis=1)
    for k in (0, 1, 4, 8, 16, 32):
        if k > n.min():
            continue
        weight = (k * signal / (k * signal + noise))[:, None]
        avg = (1 - weight) * p + weight * q
        extra = weight**2 * var * (1 / max(k, 1) - 1 / n)
        scores = avg**2 - 2 * avg * target + target + extra
        diff = baseline - scores.sum(axis=1)
        res[k] = {
            "weight": float(weight.mean()),
            "brier": float(scores.sum(axis=1).mean()),
            "correct_root_brier": float(scores[np.arange(10), root].mean()),
            "improvement_ci_tasks": np.quantile(
                diff[index].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    return res


if __name__ == "__main__":
    out = {}
    for subset, data in [("all", raw), ("first_task", raw[cold])]:
        istree = tree.loc[data.index]
        out[subset] = estimate(counts(data[istree]), counts(data[~istree]))
    Path("shrink.json").write_text(json.dumps(out, indent=2) + "\n")
