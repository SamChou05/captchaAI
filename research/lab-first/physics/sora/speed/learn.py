"""Compare equal-budget speed labels for ranking previously unseen Sora shots."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import quality, retention, standard

from pace import REPS, matrix, raw, simplex, split_votes, summarize


def predictions(d):
    y = d["counts"] / d["counts"].sum(1, keepdims=True)
    votes = split_votes(d["counts"], 3)[0]
    pred = raw(d)
    names = list(d["names"])
    blend = np.mean([pred[k] for k in ["codex_full", "qwen_full"]], axis=0)
    pred["mean"] = blend
    pred["uniform"] = np.full_like(blend, 1 / 3)
    pred["shrunk_mean"] = 0.25 * blend + 0.75 / 3
    compact = [
        names.index(k)
        for k in (
            "codex_full_slow",
            "codex_full_fast",
            "flow_full_speed_p90",
            "log_speed",
        )
        if k in names
    ]
    settings = {"main": matrix(d), "compact": d["features"][:, compact]}
    for f in np.unique(d["folds"]):
        test = d["folds"] == f
        pool = np.flatnonzero(~test)
        for j in range(REPS):
            pick = np.random.default_rng(233 * f + j).permutation(pool)
            for size in (32, 64, 128):
                tr = pick[:size]
                targets = {
                    "human": votes[j, :, 0, :],
                    "mean": blend[0],
                    "codex": pred["codex_full"][0],
                    "qwen": pred["qwen_full"][0],
                    "many": y,
                }
                labels = np.column_stack(list(targets.values()))
                for method, x in settings.items():
                    z = standard(x, tr)
                    center = labels[tr].mean(axis=0)
                    beta = np.linalg.solve(
                        z[tr].T @ z[tr] + 10 * np.eye(z.shape[1]),
                        z[tr].T @ (labels[tr] - center),
                    )
                    scores = center + z[test] @ beta
                    for src, estimate in zip(
                        targets, np.split(scores, len(targets), axis=1), strict=True
                    ):
                        key = f"{size}_{method}_{src}"
                        if key not in pred:
                            pred[key] = np.zeros((REPS, *y.shape))
                        pred[key][j, test] = simplex(estimate)
    return pred, y


if __name__ == "__main__":
    data = dict(np.load(sys.argv[1]))
    pred, y = predictions(data)
    comparisons = [
        ("128_main_human", "128_main_mean"),
        ("128_compact_human", "128_compact_mean"),
        ("128_main_human", "mean"),
        ("128_main_human", "shrunk_mean"),
    ]
    result = summarize(data, pred, y[None], comparisons, int(sys.argv[2]))
    if "log_speed" in data["names"]:
        score = data["features"][:, list(data["names"]).index("log_speed")]
        result["direct_speed_ranking"] = {
            k: float(quality(retention(v[None], data["folds"], rate), y[None, :, c])[0])
            for c, (k, v, rate) in enumerate(
                [
                    ("slow", -score, 0.2),
                    ("normal", -abs(score), 0.5),
                    ("fast", score, 0.2),
                ]
            )
        }
    print(json.dumps(result, indent=2))
