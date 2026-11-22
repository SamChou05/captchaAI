"""Evaluate first and later votes with audience experience held explicit."""

import json
from pathlib import Path

import numpy as np
from analyze import fit, metric

STAGES = ("first", "next3", "fifth_tenth", "eleventh_plus", "first4", "all")
BUDGET = 8


def draw(rows, stage, rng):
    counts = np.array([r["input_" + stage] for r in rows])
    assert (counts.sum(1) >= BUDGET).all()
    return np.array(
        [
            rng.multivariate_hypergeometric(c, BUDGET) @ [1, 2, 3] / BUDGET
            for c in counts
        ]
    )


def evaluate(rows, target):
    rows = [r for r in rows if sum(r["reference_first"]) > 0]
    tags = np.array([r["contest"] for r in rows])
    masks = [tags == cid for cid in sorted(set(tags))]
    assert all(sum(m) >= 4 for m in masks)
    ref = np.array([r["reference_" + target] for r in rows])
    values = (
        np.column_stack((ref @ np.array([1, 2, 3]), ref[:, 2]))
        / ref.sum(axis=1)[:, None]
    )

    def center(data):
        out = data.astype(float).copy()
        for m in masks:
            out[m] -= data[m].mean(axis=0)
        return out

    tgt = center(values[:, 0])
    features = np.array(
        [[r["codex"], r["specialist"], np.log1p(r["caption_words"])] for r in rows]
    )
    x = center(features)

    def evaluate(pred):
        return np.stack([metric(pred[mask], values[mask]) for mask in masks])

    def fuse(x):
        pred = np.zeros(len(rows))
        for m in masks:
            pred[m] = x[m] @ fit(x[~m], tgt[~m])
        return evaluate(pred)

    models = {
        "random": [evaluate(x[:, 0] * 0)],
        "codex": [evaluate(x[:, 0])],
        "specialist": [evaluate(x[:, 1])],
        "fusion": [fuse(x)],
    }
    rng = np.random.default_rng(117)
    for _ in range(100):
        for k in STAGES:
            rating = center(draw(rows, k, rng))
            models.setdefault(k, []).append(evaluate(rating))
            models.setdefault(k + "_plus", []).append(
                fuse(np.column_stack([x, rating]))
            )
            models.setdefault(k + "_codex", []).append(
                fuse(np.column_stack([x[:, 0], rating]))
            )
    models = {k: np.mean(x, axis=0) for k, x in models.items()}
    n = len(masks)
    sample = rng.multinomial(n, np.full(n, 1 / n), size=5000) / n
    report = {"n": len(rows), "cartoons": n, "votes": int(ref.sum()), "metrics": {}}
    for k, v in models.items():
        delta = sample @ (v - models["codex"])
        ci = np.quantile(delta, [0.025, 0.975], axis=0)
        report["metrics"][k] = {
            "mean": v.mean(axis=0).tolist(),
            "delta_interval": ci.tolist(),
        }
    return report


def run():
    cases = json.loads(Path("cold_ratings.json").read_text())
    counts = json.loads(Path("cohorts.json").read_text())
    for pair, r in zip(cases, counts):
        assert pair["contest"] == r["contest"] and pair["index"] == r["index"]
        assert (
            pair["reference"] == r["reference_all"] and pair["cold"] == r["input_first"]
        )
        pair.update(r)
    return {phase: evaluate(cases, phase) for phase in ("first", "all")}
