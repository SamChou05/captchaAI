"""Train a temporal sampler on 128 matched examples and test action recognition on other clips."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import choices, evaluate, load
from windows import maximum

DRAWS = 30
N = 128


def folds(keys):
    items, ix = np.unique(keys, return_inverse=True)
    rng = np.random.default_rng(98)
    return (rng.permutation(len(items)) % 5)[ix]


def features(d, rich):
    cols = [np.broadcast_to(np.eye(9), (len(d["ids"]), 9, 9)), d["motion"]]
    if rich:
        cols += [d[k][:, :, None] for k in ("csn", "ddm", "diff")]
    x = np.concatenate(cols, axis=-1)
    return x - x.mean(axis=1, keepdims=True)


def regress(x, targets, ix, te):
    train = x[ix].reshape(-1, x.shape[-1])
    sd = np.maximum(train.std(0), 1e-8)
    train = train / sd
    values = targets.reshape(-1, targets.shape[-1])
    beta = np.linalg.solve(
        train.T @ train + 10 * np.eye(train.shape[1]), train.T @ values
    )
    return x[te] @ (beta / sd[:, None])


def run(d, a, fold, marked, rich):
    score = choices(d, a)
    x = features(d, rich)
    names = ["human", "ddm", "csn", "diff", "confidence", "gold_class_peak"]
    selected = {name: np.zeros((DRAWS, len(x), 9)) for name in names}
    actual = []
    for k in np.unique(fold):
        test = fold == k
        possible = ~test
        if marked:
            possible &= np.isfinite(d["action"]).any(axis=1)
        pool = np.flatnonzero(possible)
        for j in range(DRAWS):
            rng = np.random.default_rng(10400 * k + j)
            sample = rng.choice(pool, size=N, replace=False)
            labels = d["action"][sample]
            keep = np.isfinite(labels) if marked else ~np.isnan(labels)
            # Uniform random original annotate-and-review trace per source clip.
            people = np.where(keep, rng.random(labels.shape), -1).argmax(axis=1)
            assert keep[np.arange(N), people].all()
            points = labels[np.arange(N), people]
            actual.append(int(np.isfinite(points).sum()))
            points = np.where(np.isfinite(points), points, 2)
            locations = abs(points[:, None] - d["centers"][sample]).argmin(1)
            y = np.eye(9)[locations]
            targets = np.stack([y] + [score[n][sample] for n in names[1:]], axis=-1)
            pred = regress(x, targets, sample, test)
            for i, name in enumerate(names):
                selected[name][j, test] = maximum(pred[:, :, i])
    weights = {k: v.mean(0) for k, v in selected.items()}
    weights["center"] = score["center"]
    weights["uniform4"] = score["uniform4"]
    out = evaluate(d, a, weights, "human")
    out["mean_marks"] = np.mean(actual)
    out["center_rate"] = {k: float(v[:, 4].mean()) for k, v in weights.items()}
    out["seed_top1_p10_p90"] = {
        name: np.percentile((v * a["hit1"][:, :9]).sum(-1).mean(-1), [10, 90]).tolist()
        for name, v in selected.items()
    }
    return out


if __name__ == "__main__":
    result = {}
    for model in ["r3d", "mvit"]:
        data, output = load(model)
        result[model] = {}
        for key in ("ids", "category"):
            partition = folds(data[key])
            for rich in (False, True):
                for marked in (False, True):
                    group = "/".join(
                        [
                            key,
                            "specialists" if rich else "pixels",
                            "marks" if marked else "attempts",
                        ]
                    )
                    result[model][group] = run(data, output, partition, marked, rich)
    print(json.dumps(result, indent=2))
