"""Can many short independent gestures improve a shared beat choice?"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from prepare import TAKES
from select_tracks import N, automatic, fit_predict, grouped_sum, user_roles
from summarize import bootstrap

CONDITIONS = [
    ("cold1", 3),
    ("cold2", 3),
    ("cold4", 3),
    ("cold4", 5),
    ("warm4", 3),
    ("first15", 15),
    ("full", 30),
]


def groups(idx, d, n, rng):
    pools = [np.flatnonzero(idx & (d["song"] == j)) for j in range(N)]
    return np.array(
        [[rng.choice(p, n, replace=False) for _ in range(12)] for p in pools]
    ).reshape(-1, n)


def estimate(d):
    folds = np.zeros(N, dtype=int)
    for k, (_, te) in enumerate(GroupKFold(5).split(folds, groups=d["source"])):
        folds[te] = k
    people = user_roles(d)[d["person"]]
    rng = np.random.default_rng(26310)
    items = defaultdict(list)
    for rotation in range(3):
        fit = people == rotation
        supplier = people == (rotation + 1) % 3
        target = people == (rotation + 2) % 3
        total, n_train = grouped_sum(d["song"][fit], d["utility"][fit])
        pool = total / n_train
        values, n_test = grouped_sum(d["song"][target], d["utility"][target])
        y_test = values / n_test
        auto = [automatic(d["features"], pool, folds, k) for k in range(5)]
        for limit in (4, 16):
            use = np.vstack(
                [groups(fit, d, limit, rng), groups(supplier, d, limit, rng)]
            )
            song = d["song"][use[:, 0]]
            test = supplier[use[:, 0]]
            remaining = (total[song] - d["utility"][use].sum(axis=1)) / (
                n_train[song] - limit
            )
            for label, deadline in CONDITIONS:
                j = TAKES.index(label)
                mask = d["elapsed"][use, j] < deadline
                w = mask / np.maximum(mask.sum(axis=1, keepdims=True), 1)
                cue = np.einsum("nskf,ns->nkf", d["signals"][use, j], w)
                gains = np.full(len(use), np.nan)
                for k in range(5):
                    train = (~test) & (folds[song] != k) & mask.any(1)
                    te = test & (folds[song] == k)
                    x = np.concatenate([auto[k][song, :, None], cue], axis=2)
                    scores = fit_predict(
                        x, train, te, remaining[:, :, None], np.full(len(train), 1 / 12)
                    )
                    base = auto[k][song[te]].argmax(1)
                    pick = np.where(mask[te].any(1), scores[:, :, 0].argmax(1), base)
                    gains[te] = y_test[song[te], pick] - y_test[song[te], base]
                items[f"{limit} users, {label}/{deadline}"].append(
                    gains[test].reshape(N, -1).mean(1)
                )
    out = {}
    w = bootstrap(d["source"])
    for k, vals in items.items():
        v = np.mean(vals, axis=0)
        out[k] = [v.mean(), *np.quantile(w @ v, [0.025, 0.975])]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data.npz"))
    print(json.dumps(estimate(dict(np.load(ap.parse_args().data))), indent=2))
