"""Summarize the independent test of the released PrefLUT model."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge


def est(vec, ids):
    unique = np.unique(ids)
    y = np.array([vec[ids == k].mean() for k in unique])
    idx = np.random.default_rng(995).integers(len(y), size=(5000, len(y)))
    return np.r_[y.mean(), np.quantile(y[idx].mean(axis=1), [0.025, 0.975])].tolist()


def cqs(vec, ids):
    # Aggregate the two PSNR components before the nonlinear transform,
    # including within every paired bootstrap replicate.
    means = np.stack([vec[ids == u, 2:].mean(0) for u in np.unique(ids)])
    idx = np.random.default_rng(995).integers(len(means), size=(5000, len(means)))
    p, n = np.vstack([means.mean(0), means[idx].mean(1)]).T
    return np.sqrt(p * n) * (1 + (p - n) / (p + n + 1.0e-12))


def recognizer(data):
    # Orient canonical outcomes by style index, independently of the true vote.
    # Test incremental preference information beyond count marginals and the
    # model's response using a population orientation on the same references.
    ids = np.array([r["user"] for r in data])
    g = np.array([r["scene"] for r in data])
    y = np.array([r["y"] for r in data])
    true = 2 * y - 1
    mean = true * np.array([r["pop_prefer"] - 0.5 for r in data])
    cues = {
        name: np.tanh(np.array([r["arms"][name][0] for r in data])) * true
        for name in data[0]["arms"]
    }
    result = {}
    for k in [1, 2, 3, 16]:
        if "personal" + str(k) not in cues:
            continue
        name = str(k)
        p = cues["personal" + name]
        q = cues["majority" + name]
        mats = [np.column_stack([mean, q]), np.column_stack([mean, q, p - q])]
        out = []
        for feat in mats:
            pred = np.zeros(len(ids))
            for person in np.unique(ids):
                te = ids == person
                tr = (~te) & ~np.isin(g, g[te])
                fit = Ridge(alpha=1, fit_intercept=False)
                fit.fit(feat[tr], y[tr] - 0.5)
                pred[te] = (0.5 + fit.predict(feat[te])).clip(0.001, 0.999)
            out.append((((pred > 0.5) == y).astype(float), (pred - y) ** 2))
        a, b = out
        result[name] = dict(
            prior_accuracy=est(a[0], ids)[0],
            personal_accuracy=est(b[0], ids)[0],
            accuracy_gain=est(b[0] - a[0], ids),
            brier_reduction=est(a[1] - b[1], ids),
        )
    return result


def main(chronological=False):
    rows = list(
        map(
            json.loads,
            open(
                "results/chronological_raw.jsonl"
                if chronological
                else "results/preflut_raw.jsonl"
            ),
        )
    )
    assert chronological or len(rows) == 800
    groups = json.load(open("cache/scene_group.json"))
    for r in rows:
        r["scene"] = groups[r["scene"]]
    import csv
    from collections import defaultdict

    refs = defaultdict(set)
    with open("cache/PrefLUT-main/code/configs/ppsd_episode.csv") as f:
        for r in csv.DictReader(f):
            if r["role"] == "reference":
                refs[r["user_id"]].add(groups[r["dataset_scene_id"]])
    safe = (
        rows
        if chronological
        else [r for r in rows if r["scene"] not in refs[r["user"]]]
    )
    ids = np.array([r["user"] for r in safe])
    signals = {
        name: np.array([r["arms"][name] for r in safe]) for name in safe[0]["arms"]
    }
    matches = lambda x: (x > 0).astype(float) + 0.5 * (x == 0)
    out = {
        "queries": len(safe),
        "users": len(set(ids)),
        "excluded_query_reference_overlap": len(rows) - len(safe),
        "train_overlap": sum(v["train_overlap"] for v in safe),
        "pop_accuracy": est(
            matches(np.array([v["pop_prefer"] - 0.5 for v in safe])), ids
        )[0],
        "methods": {},
        "contrasts": {},
        "calibrated": recognizer(safe),
    }
    quality = {k: cqs(v, ids) for k, v in signals.items()}
    for name, m in signals.items():
        out["methods"][name] = {
            "acc": est(matches(m[:, 0]), ids)[0],
            "psnr": est(m[:, 1], ids)[0],
            "psnr_cqs": quality[name][0],
        }
    comp = [("personal" + str(k), "majority" + str(k)) for k in (1, 2, 3, 16)]
    comp += [
        ("personal1", "expected1"),
        ("personal16", "personal1"),
        ("personal3", "personal1"),
        ("personal1", "inverse1"),
    ]
    for a, b in comp:
        if a not in signals:
            continue
        v = signals[a]
        w = signals[b]
        diff = quality[a] - quality[b]
        out["contrasts"][a + " vs " + b] = dict(
            accuracy_gain=est(matches(v[:, 0]) - matches(w[:, 0]), ids),
            psnr_gain=est(v[:, 1] - w[:, 1], ids),
            psnr_cqs_gain=[diff[0], *np.quantile(diff[1:], [0.025, 0.975])],
        )
    print({k: v for k, v in out.items() if k not in ["calibrated", "contrasts"]})
    Path(
        "results/chronological.json" if chronological else "results/preflut.json"
    ).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main("--chronological" in sys.argv)
