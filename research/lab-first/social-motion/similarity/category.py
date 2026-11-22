"""A validation key from two identical action classes and one different class."""

import json
from pathlib import Path

import numpy as np

from learn import basis, getdata, group, labels, matrices
from report import bootstrap, gains


def target(trials, cats):
    a, b = matrices(trials)
    matched = cats[a] == cats[b]
    return matched.sum(axis=1) == 1, matched.argmax(axis=1)


def main():
    rows, trials, raw, train, _, _ = getdata()
    cats = np.array([r["category"] for r in rows])
    sim, _, kernel = basis(raw, train)
    test = trials["new_test"]
    mask, key = target(test, cats)
    outputs = {
        "person": labels(test),
        **{
            ("human_caption" if k == "human" else k): x[matrices(test)].argmax(axis=1)
            for k, x in sim.items()
        },
    }
    reliability = {}
    for group_name, sel in [
        ("all", mask),
        ("auto_error", mask & (outputs["ensemble"] != key)),
    ]:
        scores = {k: int((p[sel] == key[sel]).sum()) for k, p in outputs.items()}
        reliability[group_name] = {
            "trials": int(sel.sum()),
            "scores": scores,
            "median_s": float(np.median(test[sel, -1])),
        }
    g = group(trials["train"])
    cases = np.asarray([a[0] for a in g])
    valid, y = target(cases, cats)
    x = kernel[matrices(cases)]
    x -= x.mean(axis=1, keepdims=True)
    automatic = sim["ensemble"][matrices(cases)].argmax(axis=1)
    xt = kernel[matrices(test)]
    indexes = np.flatnonzero(valid)
    output = {}
    rng = np.random.default_rng(2461)
    for k, pool in [
        ("keyed", indexes),
        ("keyed_auto_error", indexes[automatic[indexes] != y[indexes]]),
    ]:
        metrics = {}
        for budget in [32, min(256, len(pool))]:
            sums = []
            for _ in range(20):
                ids = rng.choice(pool, budget, replace=False)
                human = np.array([g[i][rng.integers(len(g[i]))][3] for i in ids], int)
                keys = np.column_stack([human, y[ids], automatic[ids]])
                targets = np.eye(3)[keys].transpose(0, 2, 1).reshape(-1, 3) - 1 / 3
                f = x[ids].reshape(-1, x.shape[-1])
                w = np.linalg.solve(
                    f.T @ f + 0.1 * len(f) * np.eye(x.shape[-1]), f.T @ targets
                )
                pred = (
                    (xt.reshape(-1, len(w)) @ w).reshape(len(test), 3, 3).argmax(axis=1)
                )
                sums.append(pred == labels(test)[:, None])
            h, c, a = np.mean(sums, axis=0).T
            gain = gains(
                {"human_minus_key": h - c, "human_minus_auto": h - a}, bootstrap(test)
            )
            metrics[budget] = {
                "people": round(h.mean(), 4),
                "key": round(c.mean(), 4),
                "auto": round(a.mean(), 4),
                "gain": gain,
            }
        output[k] = {"available": len(pool), "train": metrics}
    Path("category.json").write_text(
        json.dumps({"verification": reliability, "learning": output}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
