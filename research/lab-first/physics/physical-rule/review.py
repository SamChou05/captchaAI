"""Compare adding one case-specific rule verdict to automatic physical-quality estimates."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assess import get_pairs, ridge


def estimates(data):
    # Pair IDs give the original prompt-level evaluation groups.
    a, b = get_pairs(data)
    test = np.flatnonzero(data["split"] == "test")
    folds = np.full(len(data["id"]), -1)
    folds[a] = folds[b] = np.arange(len(a)) % 5
    generator = np.eye(len(np.unique(data["generator"])))[
        np.unique(data["generator"], return_inverse=True)[1]
    ]
    y = data["human_pc"]
    machine = [
        v
        for k, v in data.items()
        if (k.endswith(("_pc", "_rule")) or k == "phyprobe")
        and not k.startswith("human")
    ]
    x = np.nan_to_num(np.column_stack(machine))
    both = np.column_stack([x, generator])
    scores = {}
    for key, features in [
        ("generator", generator),
        ("auto", both),
        ("review", np.column_stack([both, data["human_rule"]])),
    ]:
        pred = np.full(len(y), np.nan)
        for k in range(5):
            ix = test[folds[test] != k]
            feature = (features - features[ix].mean(0)) / np.maximum(
                features[ix].std(0), 0.05
            )
            hit = folds == k
            pred[hit] = ridge(feature @ feature.T / 10, ix, y)[hit]
        scores[key] = pred
    return scores


def metrics(data, estimators):
    a, b = get_pairs(data)
    y = data["human_pc"]
    mask = y[a] != y[b]
    a, b = a[mask], b[mask]

    def hit(delta):
        return (np.sign(delta * (y[a] - y[b])) + 1) / 2

    auto = estimators["auto"]
    extra = estimators["review"]
    baseline = hit(auto[a] - auto[b])
    delta_a = hit(extra[a] - auto[b])
    delta_b = hit(auto[a] - extra[b])
    out = {
        "generator_mean": hit(estimators["generator"][a] - estimators["generator"][b]),
        "baseline": baseline,
        "one_random": (delta_a + delta_b) / 2,
        "review_top": np.where(auto[a] >= auto[b], delta_a, delta_b),
        "both": hit(extra[a] - extra[b]),
    }
    has_bad = data["human_rule"][:, 1] > 0
    top = np.where(auto[a] >= auto[b], a, b)
    out["veto_top"] = np.where(has_bad[top], 1 - baseline, baseline)
    for name, val in data.items():
        if name.endswith("_rule") and not name.startswith("human"):
            bad = val.argmax(1) == 1
            out[name + "_veto"] = np.where(bad[top], 1 - baseline, baseline)
    n = len(a)
    draws = np.random.default_rng(2006).integers(n, size=(5000, n))
    table = {}
    for name, result in out.items():
        diff = result - baseline
        table[name] = {
            "n": n,
            "hits": result.sum(),
            "acc": result.mean(),
            "fix": diff[diff > 0].sum(),
            "hurt": -diff[diff < 0].sum(),
            "gain_ci": [
                diff.mean(),
                *np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
            ],
        }
    return table


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    print(json.dumps(metrics(d, estimates(d)), indent=2))
