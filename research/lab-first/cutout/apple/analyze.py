"""Replay subject selection using per-object click counts and full-resolution IoUs."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def tap_values(row, kind):
    counts = row["counts"][kind]
    labels = np.array([int(k) for k in counts])
    n = np.array(list(counts.values()))
    iou = np.array([row["instances"][str(i)]["iou"] if i else 0.0 for i in labels])
    baseline = row["largest_iou"]
    use_largest = np.where(labels == 0, baseline, iou)
    use_all = np.where(labels == 0, row["all_iou"], iou)
    mean = {
        kind: np.average(iou, weights=n),
        kind + "_fallback_largest": np.average(use_largest, weights=n),
        kind + "_fallback_all": np.average(use_all, weights=n),
        kind + "_success90": np.average(iou >= 0.9, weights=n),
    }
    calls = {
        "total": int(n.sum()),
        "background": int(n[labels == 0].sum()),
        "different_foreground": int(
            n[(labels != 0) & (labels != row["largest"])].sum()
        ),
        "better_than_largest": int(n[iou > baseline].sum()),
        "worse_than_largest": int(n[iou < baseline].sum()),
        "same_as_largest": int(n[iou == baseline].sum()),
    }
    return mean, calls


def metrics(row):
    largest = row["largest_iou"]
    vals = {
        "largest": largest,
        "largest_success90": float(largest >= 0.9),
        "all_foreground": row["all_iou"],
        "oracle": row["best_iou"],
    }
    for kind in row["counts"]:
        vals.update(tap_values(row, kind)[0])
    return vals


def describe(rows, detail=True):
    data = [metrics(r) for r in rows]
    stats = {k: np.array([item[k] for item in data]) for k in data[0]}
    sources, index = np.unique([r["source_hash"] for r in rows], return_inverse=True)
    n = len(sources)
    draw = np.random.default_rng(2111).multinomial(n, np.full(n, 1 / n), size=10000)[
        :, index
    ]
    weights = draw / draw.sum(1, keepdims=True)
    comparisons = [
        ("human", "largest"),
        ("human", "center"),
        ("human", "simulator"),
        ("human_fallback_largest", "largest"),
        ("human_fallback_largest", "center_fallback_largest"),
        ("human_fallback_largest", "simulator_fallback_largest"),
        ("center", "largest"),
        ("simulator", "largest"),
        ("oracle", "largest"),
    ]
    deltas = {}
    for a, b in comparisons:
        if a not in stats or b not in stats:
            continue
        delta = stats[a] - stats[b]
        deltas[f"{a} - {b}"] = [
            delta.mean(),
            *np.quantile(weights @ delta, [0.025, 0.975]),
        ]
    sizes = [sum(r["counts"]["human"].values()) for r in rows]
    count = Counter()
    for r in rows:
        count.update(tap_values(r, "human")[1])
    out = {
        "objects": len(rows),
        "photos": n,
        "instances_per_object": dict(
            sorted(Counter(len(r["instances"]) for r in rows).items())
        ),
        "human_taps": dict(count),
        "oracle_under_50": [r["stem"] for r in rows if r["best_iou"] < 0.5],
        "mean_per_object": {k: a.mean() for k, a in stats.items()},
        "contrasts": deltas,
        "pooled_with_real_tap_weights": {
            k: float(np.average(stats[k], weights=sizes))
            for k in ["human", "largest", "center", "human_fallback_largest"]
        },
    }
    if detail:
        multi = [r for r in rows if len(r["instances"]) > 1]
        if multi:
            out["multi"] = describe(multi, False)
    return out


def run(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == 150
    g = [r for r in rows if r["dataset"] == "GrabCut"]
    b = [r for r in rows if r["dataset"] == "Berkeley"]
    gh = {r["source_hash"] for r in g}
    new = [r for r in b if r["source_hash"] not in gh]
    count = Counter(r["source_hash"] for r in rows)
    unique = [r for r in b if count[r["source_hash"]] == 1]
    assert [len(s) for s in (g, b, new, unique)] == [50, 100, 83, 77]
    return {
        name: describe(s)
        for name, s in [
            ("grabcut", g),
            ("berkeley_all", b),
            ("berkeley_new", new),
            ("berkeley_unique", unique),
        ]
    }


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("objects.jsonl")
    )
    print(json.dumps(run(path), indent=2))
