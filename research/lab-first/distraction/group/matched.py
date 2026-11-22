"""Exploratory matched-label and same-item controls after prospective analysis."""

import json
from pathlib import Path

import numpy as np

from autobits import NAMES, records
from autofit import DRAWS, predict
from automatic import BOOT, update, votes
from autometrics import interval, score, weighted_truth


def alternate_votes(items):
    rng = np.random.default_rng(10364)
    rows = [r["people"][1]["initial"] for r in items]
    return np.stack(
        [np.stack([z[rng.integers(len(z))] for z in rows]) for _ in range(DRAWS)]
    ).astype(float)


def compare(pred, target, k, actual, alternative, truth, a):
    # Retain identical classifier and label budget for human, early and Qwen supervision.
    y, w = truth
    names = [
        "human_student",
        "early_student",
        "qwen_student",
        "reader_student",
        "prior",
        "updated",
    ]
    scores = {n: pred[n][:, :, k] for n in names}
    baseline = scores["prior"]
    bit = actual[:, :, k]
    scores["item"] = update(baseline, bit, a)
    pairs = [
        ("human_student", n)
        for n in ["early_student", "qwen_student", "reader_student", "prior"]
    ]
    pairs.extend([("updated", "prior"), ("item", "prior")])
    if target == "any":
        # Match amount and univariate distribution of information via shuffled votes among
        # photos assigned to the same prior-probability quintile. Render simpler signals
        # on the baseline's scale by matching means, without ever using panel-3 outcomes.
        rng = np.random.default_rng(58831)
        bins = np.digitize(baseline[0], np.quantile(baseline[0], [0.2, 0.4, 0.6, 0.8]))
        perm = bit.copy()
        for row in perm:
            for g in np.unique(bins):
                ii = bins == g
                row[ii] = rng.permutation(row[ii])
        scores["stratified_shuffle"] = update(baseline, perm, a)
        active = alternative[:, :, 1]
        outside = active * (1 - alternative[:, :, 0])
        for name, proxy in [("active", active), ("active_excluding_primary", outside)]:
            centered = (proxy - proxy.mean(1, keepdims=True)) + baseline.mean()
            scores[name] = update(baseline, centered, a).clip(0, 1)
        pairs.extend(
            ("item", n)
            for n in ["stratified_shuffle", "active", "active_excluding_primary"]
        )
    vals = {n: score(s, y, w) for n, s in scores.items()}
    return dict(
        alpha=a,
        metrics={n: {k: v[0] for k, v in r.items()} for n, r in vals.items()},
        effects={
            n + "−" + b: {
                key: interval(val - vals[b][key]) for key, val in vals[n].items()
            }
            for n, b in pairs
        },
    )


def run():
    first = records()
    new = records(True)
    frozen = json.loads(Path("frozen.json").read_text())
    report = {}
    for cohort, dst in [("discovery", None), ("replication", new)]:
        current = first if dst is None else new
        actual = votes(current)
        alternate = alternate_votes(current)
        y, w = weighted_truth(current, [3], BOOT)
        frame = {}
        for name in ["new_photo", "historical"]:
            pred = predict(first, dst, name == "historical")
            tasks = {}
            for k, target in enumerate(NAMES):
                alpha = frozen[name][target]["comparators"]["brier"]["alpha"]
                tasks[target] = compare(
                    pred, target, k, actual, alternate, (y[:, :, k], w), alpha
                )
            frame[name] = tasks
        report[cohort] = frame
    return report


if __name__ == "__main__":
    Path("matched.json").write_text(
        json.dumps(run(), indent=2, ensure_ascii=False) + "\n"
    )
