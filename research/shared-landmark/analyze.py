"""Can a few first-listed human marks select a landmark that strangers also mark?"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

RADIUS = 0.05
REPEATS = 24
BUDGETS = (1, 3, 5)
WEIGHTS = (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
FOLDS = np.repeat(np.random.default_rng(622).permutation(20) % 5, 20)


def predict(x, labels, train, test):
    _n, c, d = x.shape
    model = HistGradientBoostingRegressor(
        max_iter=90,
        max_leaf_nodes=15,
        l2_regularization=1,
        early_stopping=False,
        random_state=584,
    )
    model.fit(x[train].reshape(-1, d), labels[train].ravel())
    return model.predict(x[test].reshape(-1, d)).reshape(-1, c)


def fit(data, folds):
    x, n, d = data["features"], data["n"], data["distances"]
    labels = (d <= RADIUS).sum(axis=2) / n[:, None, None]
    preds = np.full((5, len(x), 2, x.shape[1]), np.nan)
    for split in range(5):
        withheld = np.isin(folds, [split, (split + 1) % 5])
        for task in range(2):
            preds[split, withheld, task] = predict(
                x, labels[:, task], ~withheld, withheld
            )
    return preds


def score(data, preds, folds):
    n, distances, x = data["n"], data["distances"], data["features"]
    rng = np.random.default_rng(362)
    scores = np.zeros((5, 400, 2, len(BUDGETS), len(WEIGHTS)))
    ref = np.zeros((400, 2, 5))
    for i in range(400):
        d = distances[i, :, : n[i]]
        vote = d <= RADIUS
        kernel = np.exp(-0.5 * (d[0] / RADIUS) ** 2)
        pilot = np.array([rng.permutation(n[i])[:5] for _ in range(REPEATS)])
        support = (
            np.cumsum(kernel[pilot], axis=1)[:, np.array(BUDGETS) - 1]
            / np.asarray(BUDGETS)[None, :, None]
        )
        for task in range(2):
            target = (vote[task].sum(axis=0) - vote[task][pilot].sum(axis=1)) / (
                n[i] - 5
            )
            close = d[0, pilot[:, 0]].argmin(-1)
            fixed = [
                target.mean(),
                target[:, x[i, :, 0].argmax()].mean(),
                target[np.arange(REPEATS), close].mean(),
                target[np.arange(REPEATS), support[:, -1].argmax(-1)].mean(),
                target.max(axis=-1).mean(),
            ]
            ref[i, task] = fixed
            for split in (folds[i], (folds[i] - 1) % 5):
                prior = preds[split, i, task]
                for j, weight in enumerate(WEIGHTS):
                    point = np.argmax(prior + weight * support, axis=-1)
                    scores[split, i, task, :, j] = target[
                        np.arange(REPEATS)[:, None], point
                    ].mean(0)
    return scores, ref


def describe(delta):
    by_class = delta.reshape(20, 20).mean(1)
    draws = np.random.default_rng(624).integers(20, size=(10000, 20))
    return {
        "mean": delta.mean(),
        "interval": np.quantile(by_class[draws].mean(1), [0.025, 0.975]).tolist(),
    }


def run(data, preds, folds):
    scores, ref = score(data, preds, folds)
    result = {}
    base_names = [
        "random_candidate",
        "farthest_from_center",
        "one_alone",
        "five_alone",
        "best_with_hindsight",
    ]
    for t, task in enumerate(["first", "any"]):
        test = scores[folds, np.arange(400), t]
        outcomes = dict(zip(base_names, ref[:, t].T))
        outcomes["learned"] = test[:, 0, 0]
        tuning = {}
        for b, k in enumerate(BUDGETS):
            weight_indices = []
            for split in range(5):
                valid = folds == (split + 1) % 5
                weight_indices.append(scores[split, valid, t, b, :].mean(0).argmax())
            tuning[k] = [WEIGHTS[j] for j in weight_indices]
            outcomes[f"learned_plus_{k}"] = test[
                np.arange(400), b, np.array(weight_indices)[folds]
            ]
        result[task] = {
            "score_pct": {k: 100 * s.mean() for k, s in outcomes.items()},
            "gain_pp": {
                str(k): describe(
                    100 * (outcomes[f"learned_plus_{k}"] - outcomes["learned"])
                )
                for k in BUDGETS
            },
            "weights": tuning,
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--within-category", action="store_true")
    args = p.parse_args()
    folds = np.tile(np.arange(20) % 5, 20) if args.within_category else FOLDS
    with np.load(args.data) as source:
        data = dict(source)
    preds = fit(data, folds)
    if not args.within_category:
        np.save(args.data.with_suffix(".predictions.npy"), preds)
    print(json.dumps(run(data, preds, folds), indent=2))


if __name__ == "__main__":
    main()
