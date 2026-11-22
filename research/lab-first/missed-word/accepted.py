"""Marginal information in the identity of a successful multi-key tap."""

import itertools
import json
import math

import numpy as np
from common import Summary, fit, projected, read, top


def cases(rows):
    samples = []
    for i, r in enumerate(rows):
        y = r["missed"]
        n, m = y.shape
        if n < 4:
            continue
        for a, b in itertools.combinations(range(n), 2):
            key = (y[a] * y[b]).astype(bool)
            if not 1 < key.sum() < m:
                continue
            remaining = np.delete(y, [a, b], axis=0)
            for donor in remaining:
                others = (remaining.sum(0) - donor) / (len(remaining) - 1)
                options = projected(donor)
                for pos in options:
                    if not pos or not key[pos - 1]:
                        continue
                    weight = 1 / math.comb(n, 2) / len(remaining) / len(options)
                    marked = (np.arange(m) == pos - 1).astype(float)
                    count = np.full(m, key.sum())
                    known = np.column_stack([r["x"], count])[key]
                    full = np.column_stack([known, marked[key]])
                    samples.append(
                        {
                            "img": i,
                            "fold": r["fold"],
                            "truth": others[key],
                            "known": known,
                            "full": full,
                            "pick": marked[key],
                            "indices": key,
                            "prob": weight,
                        }
                    )
    return samples


def estimate(records):
    items = cases(records)
    truth = np.concatenate([x["truth"] for x in items])
    sizes = np.array([len(x["truth"]) for x in items])
    folds = np.repeat([x["fold"] for x in items], sizes)
    weights = np.repeat(np.array([x["prob"] for x in items]) / sizes, sizes)
    for mode in ("known", "full"):
        matrix = np.vstack([x[mode] for x in items])
        out = np.empty_like(truth)
        for f in np.unique(folds):
            test = folds == f
            out[test] = fit(matrix[~test], truth[~test], weights[~test], matrix[test])
        ptr = 0
        for n, item in zip(sizes, items):
            item[mode] = out[ptr : ptr + n]
            ptr += n
    metrics = Summary(records)
    for item in items:
        r = records[item["img"]]
        y = item["truth"]
        options = {k: item[k] for k in ("known", "full", "pick")}
        options["uniform"] = np.ones(len(y))
        options.update({k: v[item["indices"]] for k, v in r["estimates"].items()})
        for k, v in options.items():
            metrics.add("repair/" + k, r["prompt"], top(v) @ y, item["prob"])
            if k not in ("known", "full"):
                continue
            metrics.add(
                "brier/" + k, r["prompt"], (v**2 - 2 * v * y + y).mean(), item["prob"]
            )
    return {
        "candidate_images": sum(len(r["missed"]) >= 4 for r in records),
        "unique_accepted_images": len({x["img"] for x in items}),
        "unique_accepted_prompts": len({records[x["img"]]["prompt"] for x in items}),
        "effective_images": sum(x["prob"] for x in items),
        "scores": metrics.report(
            [
                ("repair/full", "repair/known"),
                ("brier/full", "brier/known"),
                ("repair/pick", "repair/uniform"),
                ("repair/pick", "repair/codex"),
                ("repair/pick", "repair/blend"),
            ]
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {name: estimate(read(name, 6)) for name in ("evalmuse", "skill")},
            indent=2,
            allow_nan=False,
        )
    )
