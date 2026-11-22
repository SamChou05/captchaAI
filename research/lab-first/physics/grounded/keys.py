"""Measure independent human and machine agreement with a two-person consensus key."""

import itertools

import numpy as np
from common import (
    AXES,
    MODEL_NAMES,
    bands_for,
    data_arrays,
    interval,
    pack,
    predict,
    splits,
)


def key(rows):
    n = len(rows)
    out = {}
    group = np.array([r["group"] for r in rows])
    view = data_arrays(rows, with_codex=True)
    enough = np.array([len(r["votes"]) >= 3 for r in rows])
    for axis, criterion in enumerate(AXES[:2]):
        raw = {
            name: np.sign(np.array([r[name + "_pos"][axis] for r in rows]) - 0.5) * 0.5
            + 0.5
            for name in MODEL_NAMES
        }
        raw.update(
            {"constant_high": np.ones(n, bool), "constant_low": np.zeros(n, bool)}
        )
        raw["ensemble"] = np.empty(n, bool)
        for te, trainvotes in splits(rows):
            tr = np.array([bool(v) for v in trainvotes]) & ~te
            score = np.array(
                [
                    np.mean([u[axis] >= 4 for u in v.values()]) if v else 0.0
                    for v in trainvotes
                ]
            )
            raw["ensemble"][te] = predict(view, score, np.ones(n), tr, te) >= 0.5
        numer = {m: np.zeros(n) for m in ["human", *raw]}
        denom = np.zeros(n)
        for i, row in enumerate(rows):
            people = list(row["votes"].values())
            options = list(itertools.permutations(people, 3))
            for a, b, c in options:
                label = a[axis] >= 4
                if label != (b[axis] >= 4):
                    continue
                weight = 1 / len(options)
                denom[i] += weight
                for m in numer:
                    pred = c[axis] >= 4 if m == "human" else raw[m][i]
                    numer[m][i] += weight * (0.5 if pred == 0.5 else pred == label)
        out[criterion] = {}
        for pop, select in [
            ("all", enough),
            ("models_disagree", enough & (raw["qwen"] != raw["phyjudge"])),
        ]:
            w = denom[select]
            if not w.sum():
                continue
            boot = bands_for(group[select])

            def effect(x):
                v = x[select]
                return pack(v.sum() / w.sum(), (boot @ v) / (boot @ w))

            out[criterion][pop] = {
                "eligible": int(len(w)),
                "key_yield": interval(boot, w),
                "agreement": {m: effect(x) for m, x in numer.items()},
                "human_minus": {m: effect(numer["human"] - numer[m]) for m in raw},
            }
    return out
