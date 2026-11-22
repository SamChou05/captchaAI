"""Exploratory cold-start transfer of one random choice per training pair."""

import json
from pathlib import Path

import numpy as np
from analyze import KINDS, interval


def agreement(score, frac):
    return 0.5 + np.sign(score) * (frac - 0.5)


def predict(x, target, train, test):
    scale = np.maximum(x[train].std(0), 1e-5)
    feats = x[train] / scale
    coef = np.linalg.solve(
        feats.T @ feats + len(train) * 0.1 * np.eye(x.shape[1]), feats.T @ target
    )
    return (x[test] / scale) @ coef


def run():
    with np.load("records.npz") as d, np.load("photo_predictions.npz") as p:
        use = d["photo_y_x"][:, 0] >= 0
        assert np.array_equal(d["item"][use], p["item"])
        group = d["photo_y_x"][use, 0]
        frac = d["n1"][use] / 5
        fold = p["fold"]
        scores = np.concatenate([d[k][use] for k in KINDS], axis=2).astype(float)
        raw = np.stack([d[k][use, 0, 0] - d[k][use, 1, 0] for k in KINDS[:-1]], 1)
        high = (p["base"][:, 0] - 0.5) * p["orient"]
    # Ridge with a side-symmetric predictor and differences normalized within each pair.
    x = (scores[:, 0] - scores[:, 1]) / (1e-8 + np.abs(scores).sum(1))
    pseudo = (1 + np.sign(raw).mean(1)) / 2
    consensus = agreement(pseudo - 0.5, frac)
    milo = agreement(raw[:, 3], frac)
    strong = agreement(high, frac)
    unlimited = np.empty(len(frac))
    for f in range(5):
        train = np.flatnonzero(fold != f)
        test = fold == f
        unlimited[test] = predict(x, pseudo[train] - 0.5, train, test)
    automatic = agreement(unlimited, frac)
    reps = 30
    out = {
        "unlimited_pseudo": float(automatic.mean()),
        "frozen_4_metric_consensus": float(consensus.mean()),
        "milo": float(milo.mean()),
        "large_label_fusion": float(strong.mean()),
    }
    for n in [256, 1024]:
        rng = np.random.default_rng(142)
        a = np.full((reps, len(frac), 4), np.nan)
        for rep in range(reps):
            for f in range(5):
                test = fold == f
                train = rng.choice(np.flatnonzero(~test), n, replace=False)
                targets = (
                    np.stack(
                        [rng.binomial(1, frac[train]), pseudo[train], frac[train]], 1
                    )
                    - 0.5
                )
                estimate = predict(x, targets, train, test)
                hybrid = (estimate[:, 0] + unlimited[test]) / 2
                estimate = np.column_stack([estimate, hybrid])
                a[rep, test] = agreement(estimate, frac[test, None])
        assert np.isfinite(a).all()
        means = a.mean(axis=(0, 1))
        row = a.mean(axis=0)
        d = {
            "one_vote": float(means[0]),
            "pseudo": float(means[1]),
            "all_5_votes": float(means[2]),
            "one_vote_draw_sd": float(a[:, :, 0].mean(1).std(ddof=1)),
        }
        for name, other in [
            ("fitted_pseudo", row[:, 1]),
            ("frozen_consensus", consensus),
            ("milo", milo),
            ("large_label_fusion", strong),
        ]:
            gap = row[:, 0] - other
            d["vs_" + name] = {"gain": float(gap.mean()), "ci": interval(gap, group)}
        gap = row[:, 3] - automatic
        d["hybrid"] = float(means[3])
        d["hybrid_vs_unlimited"] = {
            "gain": float(gap.mean()),
            "ci": interval(gap, group),
        }
        out[n] = d
    return out


if __name__ == "__main__":
    Path("transfer_results.json").write_text(json.dumps(run(), indent=2) + "\n")
