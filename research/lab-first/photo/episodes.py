"""Construct user- and scene-held-out episodes and freeze predictions from each fit."""

import json
from pathlib import Path

import numpy as np

from link import NAMES, Kernel, learn, predict
from marginal import data
from prepare import subset


def others(d):
    n = len(d["style"])
    totals = np.zeros(n)
    yes = np.zeros(n)
    for ids, y in zip(d["pair"], d["label"]):
        available = (ids >= 0) & (y >= 0)
        keys, idx = np.unique(ids[available], return_index=True)
        totals[keys] += 1
        yes[keys] += y[available][idx]
    return totals, yes


def test_events(d, test, istrain, k):
    # k=1 predicts the exact chronological second trial. k=3 holds a
    # common evaluation set after all three reference opportunities.
    entries = []
    for u in test:
        ids = d["pair"][u]
        y = d["label"][u]
        if (ids[:k] < 0).any() or (y[:k] < 0).any():
            continue
        seen = set(d["g"][ids[:k]])
        if len(seen) < k:
            continue
        for j in range(k, 80) if k == 3 else [k]:
            q = ids[j]
            if q < 0 or istrain[q] or d["g"][q] in seen:
                continue
            seen.add(d["g"][q])
            if y[j] >= 0:
                entries.append([u, j])
    u, j = np.array(entries).T
    ids = d["pair"][u, :k]
    q = d["pair"][u, j]
    assert not istrain[q].any() and not istrain[ids].any()
    assert not (d["g"][ids] == d["g"][q, None]).any()
    return u, j, ids, q


def main():
    d = data()
    nt, yes = others(d)
    for fold in range(10):
        history, supply, test, valid = subset(d, fold, 10)
        for rep in range(3):
            path = Path(f"cache/marginal_{fold}_{rep}.npz")
            target = Path(f"cache/episode_{fold}_{rep}.npz")
            if target.exists() or not path.exists():
                continue
            m = dict(np.load(path))
            p = m["prior"]
            sup = m["suppliers"]
            assert (
                len(set(sup)) == 128
                and set(sup) <= set(supply)
                and not set(test) & set(history)
            )
            kernel = Kernel(d, p, valid, m["n"])
            models, meta = learn(kernel, history, sup, valid)
            exact = ((m["yes"] + 8 * p) / (m["n"] + 8)).clip(0.02, 0.98)
            fields = {
                "coef_names": list(models),
                "beta": list(models.values()),
                "details": json.dumps(meta),
                "features": NAMES,
            }
            for k in (1, 3):
                person, j, refs, q = test_events(d, test, valid, k)
                y = d["label"][person, :k]
                first = refs[:, 0]
                n = nt[first] - 1
                donor = np.where(
                    n > 0, (yes[first] - y[:, 0]) / np.maximum(n, 1), np.nan
                )
                vals = predict(kernel, models, refs, y, q, exact)
                for i, name in enumerate(["boosted", "ridge", "style"]):
                    vals[name] = m["models"][q, i]
                fields[f"methods{k}"] = list(vals)
                fields[f"pred{k}"] = np.column_stack(list(vals.values())).astype(
                    "float32"
                )
                fields[f"meta{k}"] = np.stack(
                    [
                        person,
                        q,
                        first,
                        j,
                        d["label"][person, j],
                        y[:, 0],
                        p[first],
                        donor,
                        d["hi_left"][person, j] == d["hi_left"][person, 0],
                        m["n"][q],
                    ],
                    axis=1,
                )
            np.savez_compressed(target, **fields)
            print(fold, rep, flush=True)


if __name__ == "__main__":
    main()
