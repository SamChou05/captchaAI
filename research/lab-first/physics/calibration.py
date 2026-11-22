"""Allow human evidence to reverse small predicted margins, exactly integrating sampled votes."""

import json
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from evaluate import PRIOR_POOL, bootstrap, folds, independent_outcome, matrix, score


@lru_cache(maxsize=None)
def distribution(k, a, b):
    return np.array(
        [comb(a, j) * comb(b, k - j) / comb(a + b, k) for j in range(k + 1)]
    )


def ballots(rows, anchor_probe):
    u = np.array([r["input"] for r in rows])
    w = u[:, :, 0] / u.sum(2)
    p = (1 + w[:, 0] - w[:, 1]) / 2
    result = {
        "human_1": (
            np.stack([-np.ones_like(p), np.ones_like(p)], 1),
            np.stack([1 - p, p], 1),
        )
    }
    for k in (1, 3, 5):
        diffs = np.broadcast_to(np.arange(-k, k + 1) / k, (len(rows), 2 * k + 1))
        weights = np.stack(
            [np.convolve(distribution(k, *a), distribution(k, *b)[::-1]) for a, b in u]
        )
        result[f"human_{2 * k}"] = (diffs, weights)
    models = {
        k: np.array([r["anchor_" + k] for r in rows])
        for k in ["codex", "kling", "peak"]
    }
    if anchor_probe is not None:
        models["probe"] = anchor_probe
    for name, signal in models.items():
        value = signal * np.array([1, -1])[None, :]
        result[name + "_1"] = (value, np.full(value.shape, 0.5))
        result[name + "_2"] = (
            value.mean(axis=1, keepdims=True),
            np.ones((len(rows), 1)),
        )
    return result


def expected_policy(features, signal, weights, y, tr, te):
    # Expand each training case by all its possible probe responses for the specified budget.
    shape = signal.shape
    z = np.stack([np.broadcast_to(features[:, None], shape), signal], axis=-1)
    lhs = (z[tr] * np.sqrt(weights[tr])[..., None]).reshape(-1, 2)
    rhs = (y[tr, None] * np.sqrt(weights[tr])).ravel()
    scale = np.maximum(1e-12, np.sqrt((lhs**2).sum(axis=0) / len(tr)))
    coef = (
        nnls(np.vstack([lhs / scale, np.sqrt(10) * np.eye(2)]), np.r_[rhs, [0, 0]])[0]
        / scale
    )
    margin = z[te] @ coef
    mse = ((margin - y[te, None]) ** 2 * weights[te]).sum(axis=1)
    return (np.sign(margin) * weights[te]).sum(axis=1), mse


def calibrated(rows, probe=None):
    group, splits = folds(rows)
    band = bootstrap(group)
    cols = PRIOR_POOL + ["wm_min", "wm_sparse"]
    signals = {k: matrix(rows, [k])[:, 0] for k in cols}
    if probe is not None:
        signals["phyprobe"] = probe["diff"][:, 1] - probe["diff"][:, 0]
    variants = ballots(rows, -np.sign(probe["diff"]) if probe is not None else None)
    variants = {
        "prior": (np.zeros((len(rows), 1)), np.ones((len(rows), 1))),
        **variants,
    }
    targets = {}
    fixed = ["wm_min", "ref_latent", "codex_mean", "kling_motion"]
    if probe is not None:
        fixed.append("phyprobe")
    for label in ["blind", "referenced"]:
        outcome = independent_outcome(rows, label)
        y = outcome[:, 0] - outcome[:, 1]
        arms = {}
        for rule in ["training_pick"] + fixed:
            pred = {a: np.empty(len(y)) for a in variants}
            err = {a: np.empty(len(y)) for a in variants}
            names = []
            hard = np.empty(len(y), dtype=bool)
            for tr, te in splits:
                best = rule
                if rule == "training_pick":
                    best = max(
                        signals, key=lambda k: np.dot(np.sign(signals[k][tr]), y[tr])
                    )
                names.append(best)
                x = signals[best]
                # The empirical magnitude percentile permits uncertainty-sensitive updates across metrics.
                ref = np.sort(np.abs(x[tr]))
                rank = (
                    np.sign(x) * (np.searchsorted(ref, np.abs(x)) + 1) / (len(tr) + 1)
                )
                hard[te] = np.abs(rank[te]) <= 0.5
                for a, (values, weights) in variants.items():
                    pred[a][te], err[a][te] = expected_policy(
                        rank, values, weights, y, tr, te
                    )
            wins = {a: score(outcome, x) for a, x in pred.items()}
            hardband = bootstrap(group[hard])
            arms[rule] = {
                "baseline": band(wins["prior"]),
                "fold_prior": names,
                "gain": {
                    a: band(v - wins["prior"])
                    for a, v in wins.items()
                    if a.startswith("human")
                },
                "n_low_margin": int(hard.sum()),
                "low_margin_gain": {
                    a: hardband((v - wins["prior"])[hard])
                    for a, v in wins.items()
                    if a.startswith("human")
                },
                "human_minus_model": {
                    a: band(wins["human_" + a[-1]] - v)
                    for a, v in wins.items()
                    if a != "prior" and not a.startswith("human")
                },
                "margin_mse_change": {
                    a: tuple(val / 100 for val in band(v - err["prior"]))
                    for a, v in err.items()
                    if a.startswith("human")
                },
            }
        targets[label] = arms
    return targets


if __name__ == "__main__":
    rows = json.loads(Path("records.json").read_text())
    src = Path("probe8-summary.npz")
    result = calibrated(rows, np.load(src) if src.exists() else None)
    Path("calibration.json").write_text(json.dumps(result, indent=2) + "\n")
