"""Use held-out votes to evaluate the value of reviewing the very clips being filtered."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import POS, SCALE, boot_mean, draw_boot, feature, measure, probes, standard


def fit_predict(x, counts, train, votes, levels):
    """Fit ridge to exact moments of disjoint votes rather than reuse a vote as its target."""
    z = np.column_stack([np.ones(len(x)), standard(x, train)])
    n = counts.sum(1)
    ratings = counts / n[:, None]
    y = ratings @ SCALE
    if votes is not None:
        num = votes.shape[-1]
        mean = ratings @ levels
        variance = (ratings @ (levels * levels) - mean**2) * (n - num) / (num * (n - 1))
        covariance = -(ratings @ (SCALE * levels) - mean * y) / (n - 1)
        shift = mean[train].mean()
        scale = np.sqrt(variance[train].mean() + mean[train].var())
        z = np.column_stack([z, (mean - shift) / scale])
    penalty = 10 * np.eye(z.shape[1])
    penalty[0, 0] = 0
    gram = z[train].T @ z[train] + penalty
    rhs = z[train].T @ y[train]
    if votes is not None:
        gram[-1, -1] += variance[train].sum() / scale**2
        rhs[-1] += covariance[train].sum() / scale
    beta = np.linalg.solve(gram, rhs)
    if votes is None:
        return (z[~train] @ beta)[None]
    observed = levels[votes[:, ~train, :].astype(int) - 1].mean(axis=2)
    return z[~train, :-1] @ beta[:-1] + (observed - shift) / scale * beta[-1]


def simulate(d):
    hint, y, p = probes(d)
    n = len(d["ids"])
    pred = {}
    for key, setting, k, levels in [
        ("text", "text", 0, SCALE),
        ("visual", "visual", 0, SCALE),
        ("base", "full", 0, SCALE),
        ("plus1", "full", 1, SCALE),
        ("plus3", "full", 3, SCALE),
        ("plus5", "full", 5, SCALE),
        ("binary1", "full", 1, POS),
        ("three_level1", "full", 1, np.array([1, 1, 2, 3, 3])),
        ("visual_plus1", "visual", 1, SCALE),
    ]:
        mat = feature(d, setting)
        values = np.zeros((len(hint) if k else 1, n))
        votes = hint[:, :, :k] if k else None
        for f in np.unique(d["folds"]):
            train = d["folds"] != f
            values[:, ~train] = fit_predict(mat, d["counts"], train, votes, levels)
        pred[key] = values
    boundary = np.tile(pred["base"], (len(y), 1))
    for f in np.unique(d["folds"]):
        ix = np.flatnonzero(d["folds"] == f)
        near = ix[np.argsort(pred["base"][0, ix])[12:24]]
        boundary[:, near] = pred["plus1"][:, near]
    pred["boundary60"] = boundary
    pred["one_alone"] = hint[:, :, 0]
    pred["three_alone"] = hint[:, :, :3].mean(axis=-1)
    pred["five_alone"] = hint.mean(axis=-1)
    pred["random"] = np.full((1, n), 3.0)
    pred["hindsight"] = y
    return pred, y, p


def analyze(d, boot):
    out = {}
    pred, y, p = simulate(d)
    for key, v in pred.items():
        out[key] = measure(d, v, y, p)
    for key, values in zip(d["rating_names"], d["ratings"].T, strict=True):
        result = measure(d, values[None], y, p)
        # The raw specialist logit has a different scale.
        if key in ("ppe", "phyprobe"):
            result.pop("score_mse")
        out[str(key)] = result
    if boot:
        weights = draw_boot(d, boot)
        baseline = boot_mean(d, pred["base"], y, weights)
        for key in ["plus1", "plus3", "plus5", "binary1", "boundary60"]:
            score = boot_mean(d, pred[key], y, weights)
            diff = out[key]["retained_mean"] - out["base"]["retained_mean"]
            out[key]["ci_vs_base"] = [
                diff,
                *np.percentile(score - baseline, [2.5, 97.5]).tolist(),
            ]
    return out


if __name__ == "__main__":
    boot = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    result = analyze(dict(np.load(sys.argv[1])), boot)
    print(json.dumps(result, indent=2))
