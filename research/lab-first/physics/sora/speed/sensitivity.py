"""Check sensitivity to stopped vote collection, judge overfitting and target question."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import boot_mean, draw_boot, moments, quality, retention

from pace import crossfit, fit, matrix, simplex, split_votes, summarize


def prefix(d, boot, all_training=False):
    data = np.load("labels.npz")
    assert np.array_equal(data["ids"], d["ids"])
    votes = np.eye(3)[data["prefix"]][None]
    target = votes[:, :, 3:5].mean(2)
    # Keep only five votes on each test clip. Vary the number used for calibration.
    small = d if all_training else {**d, "counts": votes.sum(axis=2)[0]}
    x = matrix(d)
    pred = {"base": crossfit(small, x)}
    for k in (1, 3):
        pred[str(k)] = crossfit(small, x, votes[:, :, :k])
    return summarize(d, pred, target, [("1", "base"), ("3", "base")], boot)


def nested(d, boot):
    votes, y = split_votes(d["counts"], 3)
    scales = (1.0, 10.0, 100.0, 1000.0)
    folds = d["folds"]
    target = d["counts"] / d["counts"].sum(1, keepdims=True)
    names = list(d["names"])
    compact = d["features"][
        :,
        [
            names.index(j)
            for j in (
                "codex_full_slow",
                "codex_full_fast",
                "flow_full_speed_p90",
                "log_speed",
            )
        ],
    ]
    models = {"compact": compact, "full": matrix(d), "extended": matrix(d, "extended")}
    result = {
        "base": np.empty((1, *target.shape)),
        "1": np.empty_like(y),
        "3": np.empty_like(y),
    }
    picked = []
    for f in np.unique(folds):
        train = folds != f
        trials = []
        for name, x in models.items():
            for lam in scales:
                loss = 0
                for v in np.unique(folds[train]):
                    pool = train & (folds != v)
                    p = simplex(fit(x, d["counts"], pool, penalty=lam))[0]
                    use = folds[~pool] == v
                    loss += np.square(p[use] - target[folds == v]).sum()
                trials.append((loss, name, lam))
        _, name, lam = min(trials)
        picked.append([name, lam])
        for key, out in result.items():
            context = None if key == "base" else votes[:, :, : int(key)]
            # Same selected feature penalty across arms; keep vote feature penalty at ten.
            out[:, ~train] = simplex(
                fit(models[name], d["counts"], train, context, penalty=lam)
            )
    scores = summarize(d, result, y, [("1", "base"), ("3", "base")], boot)
    scores["selected_by_fold"] = picked
    return scores


def general(d, boot):
    pc = dict(np.load("../dataset.npz"))
    assert np.array_equal(pc["ids"], d["ids"])
    y, p = moments(pc)
    votes, _ = split_votes(d["counts"], 3)
    truth = np.column_stack([y, p])
    weights = draw_boot(d, boot)
    table = {}
    for k in [0, 1, 3]:
        obs = votes[:, :, :k] if k else None
        score = crossfit(d, matrix(d, "extended"), obs, truth)[:, :, 0]
        keep = retention(score, d["folds"])
        point = quality(keep, y).mean()
        v = boot_mean(d, score, y[None], weights)
        if k == 0:
            base = v
            center = point
        table[str(k)] = {
            "mean_physics_rating": point,
            "positive": quality(keep, p).mean(),
            "gain_ci": [point - center, *np.percentile(v - base, [2.5, 97.5]).tolist()],
        }
    return table


if __name__ == "__main__":
    d = dict(np.load("dataset.npz"))
    n = int(sys.argv[1])
    print(
        json.dumps(
            {
                "first_five": prefix(d, n),
                "first_five_full_training": prefix(d, n, True),
                "nested": nested(d, n),
                "external": general(d, n),
            },
            indent=2,
        )
    )
