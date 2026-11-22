"""Learn a filter from individual votes, evaluated on clips from unseen prompts."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import boot_mean, draw_boot, measure, moments, probes, standard

TRIALS = 128


def teachers(d):
    scores = dict(zip(d["rating_names"], d["ratings"].T, strict=True))
    # One estimator per model family.
    chosen = [
        scores[n] for n in ("qwen_full", "codex_full", "phyprobe", "ppe") if n in scores
    ]
    return np.column_stack(chosen)


def targets(teachers, train, hint, truth):
    votes = hint[:, 0]
    return {
        "human1": votes,
        "binary": np.where(votes >= 4, 5, 1),
        "ternary": np.where(votes >= 4, 5, np.where(votes == 3, 3, 1)),
        "human2": hint[:, :2].mean(1),
        "human4": hint[:, :4].mean(1),
        "mean_of_all": truth,
        # Only ranks of these scores are evaluated.
        "auto_mean": standard(teachers, train).mean(1),
    }


def ridge_pred(kernel, train, test, target):
    k = kernel[:, train]
    k = k - k.mean(1, keepdims=True)
    k = k - k[train].mean(0)
    y = target[train]
    return k[test] @ np.linalg.solve(
        k[train] + np.eye(len(train)), y - y.mean(axis=0)
    ) + y.mean(axis=0)


def run(d, settings):
    votes = probes(d, draws=TRIALS)[0]
    y, p = moments(d)
    ts = teachers(d)
    features = d["ratings"]
    visuals = d["dino"]
    if "pe" in d:
        visuals = (visuals + d["pe"]) / 2
    result = {}
    for f in np.unique(d["folds"]):
        test = d["folds"] == f
        pool = np.flatnonzero(~test)
        for rep, individual in enumerate(votes):
            candidates = np.random.default_rng(8875 + 4000 * f + rep).permutation(pool)
            for n, models in settings.items():
                ix = candidates[:n]
                forecasts = targets(ts, ix, individual, y)
                target = np.column_stack(list(forecasts.values()))
                z = standard(features, ix)
                score_kernel = z @ z.T / 10
                kernels = {
                    "scores": score_kernel,
                    "visual": visuals,
                    "joint": score_kernel + visuals,
                }
                for method in models:
                    fit = ridge_pred(kernels[method], ix, test, target)
                    for source, values in zip(forecasts, fit.T, strict=True):
                        key = f"{n}/{method}/{source}"
                        if key not in result:
                            result[key] = np.empty((TRIALS, len(y)))
                        result[key][rep, test] = values
    for name, v in zip(d["rating_names"], d["ratings"].T, strict=True):
        result[name] = v[None]
    avg = np.zeros(len(y))
    for f in np.unique(d["folds"]):
        test = d["folds"] == f
        avg[test] = standard(ts, ~test)[test].mean(1)
    result["direct_mean"] = avg[None]
    return result, y[None], p[None]


def compare(d, boot):
    results, y, p = run(
        d, {32: ("scores",), 64: ("scores",), 128: ("scores", "visual", "joint")}
    )
    table = {}
    for name, v in results.items():
        point = measure(d, v, y, p)
        point.pop("score_mse")
        table[name] = point
    out = {"arms": table}
    if boot:
        primary = "128/scores/human1"
        weights = draw_boot(d, boot)
        b = boot_mean(d, results[primary], y, weights)
        controls = [
            "32/scores/human4",
            "64/scores/human2",
            "128/scores/binary",
            "128/scores/mean_of_all",
            "128/scores/auto_mean",
            "direct_mean",
            *d["rating_names"],
        ]
        comp = {}
        for key in controls:
            diff = b - boot_mean(d, results[key], y, weights)
            point = table[primary]["retained_mean"] - table[key]["retained_mean"]
            comp[key] = [point, *np.percentile(diff, [2.5, 97.5]).tolist()]
        out["human1_minus"] = comp
    return out


if __name__ == "__main__":
    num = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    print(json.dumps(compare(dict(np.load(sys.argv[1])), num), indent=2))
