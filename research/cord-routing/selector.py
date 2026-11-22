"""Train a ranker from one choice among endpoint-compatible cable traces."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bank import diverse
from common import FRESH, TEST, arc, get, lookup, sample
from route import assess


def features(candidate):
    """Compute geometric descriptors without inspecting reference interiors."""
    p = candidate["path"]
    length = arc(p)[-1]
    rate = np.linspace(0, length, max(5, round(length / 6) + 1))
    q = sample(p, rate)
    d = cdist(q, q)
    remote = np.abs(rate[:, None] - rate[None, :]) > 36
    repeats = ((d < 8) & remote).any(axis=1).mean()
    tangent = np.diff(q, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
    turns = 1 - (tangent[:-1] * tangent[1:]).sum(axis=1)
    return [
        candidate["prior"],
        length,
        repeats,
        turns.max(),
        turns.mean(),
        turns.sum(),
        np.log(length),
        np.linalg.norm(p[-1] - p[0]) / length,
        np.linalg.norm(q.max(axis=0) - q.min(axis=0)),
    ]


def quality(candidate, truth):
    path = candidate["path"]
    frac = np.linspace(0, 1, 101)
    p = sample(path, frac * arc(path)[-1])
    t = sample(truth, frac * arc(truth)[-1])
    assert np.allclose(p[[0, -1]], t[[0, -1]])
    full = np.mean(np.linalg.norm(p - t, axis=1) <= 12)
    middle = np.min(np.linalg.norm(candidate["mid"] - t[50], axis=1))
    stats = assess(path, truth)
    recall, precision = stats["coverage_8"], stats["precision_8"]
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0
    return full, middle, stats["ordered_12"], f1


def pick(values):
    top = np.isclose(values, np.max(values), atol=1e-9, rtol=0)
    return top / top.sum()


def reads():
    with (ROOT / "choice-labels.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 102
    decisions = {}
    for row in rows:
        pos = "ABCD".index(row["choice"])
        order = row["order"]
        decisions[int(row["record"])] = int(order[pos])
    return decisions


def examples():
    observer = reads()
    cases = {}
    for i in sorted(TEST):
        options = diverse(lookup(i, "fwd"), lookup(i, "back"))
        assert (i in observer) == (len(options) > 1)
        _, truth = get(i)
        x = np.array([features(op) for op in options])
        full, middle, ordered, f1 = np.array([quality(op, truth) for op in options]).T
        labels = {
            "expert_choice": pick(full),
            "expert_quality": full,
            "reference_point": pick(-middle),
            "model_choice": np.eye(len(options))[observer.get(i, 0)],
        }
        cases[i] = (x, labels, np.column_stack((ordered, f1)))
    return cases


def fit(cases, train):
    feature_groups = [cases[i][0] for i in train]
    x = np.concatenate([group - group.mean(0) for group in feature_groups])
    scale = x.std(0)
    scale[scale == 0] = 1
    x = x / scale
    rankers = {}
    for method in cases[train[0]][1]:
        y = np.concatenate([cases[i][1][method] for i in train])
        w = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ y)
        rankers["trained_" + method] = w / scale
    return rankers


def summarize():
    data = examples()
    train = sorted(set(data) - set(FRESH))
    assert len(train) == 75 and len(FRESH) == 35
    assert {TEST[i] for i in train}.isdisjoint(TEST[i] for i in FRESH)
    rankers = fit(data, train)
    scores = {}
    for i in FRESH:
        x, labels, outcomes = data[i]
        options = {
            "default_splice": -x[:, 0],
            "shortest": -x[:, 1],
            "longest": x[:, 1],
            "least_overlap": -x[:, 2],
            "smoothest": -x[:, 3],
            "direct_model": labels["model_choice"],
            "best_outer_order": outcomes[:, 0],
            "same_image_reference_point": labels["reference_point"],
        }
        options.update({method: x @ w for method, w in rankers.items()})
        scores[i] = {name: pick(s) @ outcomes for name, s in options.items()}
    names = sorted(next(iter(scores.values())))
    photos = sorted({TEST[i] for i in FRESH})
    points = {}
    for label in names:
        points[label] = 100 * np.array(
            [
                np.mean([scores[i][label] for i in FRESH if TEST[i] == photo], axis=0)
                for photo in photos
            ]
        )
    draws = np.random.default_rng(927).integers(len(photos), size=(10000, len(photos)))
    contrasts = {}
    for a, b in [
        ("direct_model", "default_splice"),
        ("trained_expert_choice", "default_splice"),
        ("trained_expert_choice", "smoothest"),
        ("trained_expert_choice", "trained_model_choice"),
        ("trained_expert_choice", "direct_model"),
        ("trained_reference_point", "trained_model_choice"),
        ("best_outer_order", "direct_model"),
    ]:
        delta = points[a] - points[b]
        contrasts[a + " minus " + b] = {
            "mean_pp": delta.mean(axis=0).tolist(),
            "intervals": np.quantile(
                delta[draws].mean(axis=1), (0.025, 0.975), axis=0
            ).T.tolist(),
        }
    return {
        "metrics": ["ordered_within_12px", "outer_f1_within_8px"],
        "scores_pct": {k: v.mean(axis=0).tolist() for k, v in points.items()},
        "differences": contrasts,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
