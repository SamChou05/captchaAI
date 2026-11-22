"""Score human, fixed and automated 16-frame sampling strategies on Kinetics-400."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from windows import mark_weights, maximum, policies


def load(test):
    d = dict(np.load("labels.npz"))

    def match(path):
        x = dict(np.load(path))
        lookup = {name: i for i, name in enumerate(x["ids"])}
        assert len(lookup) == len(x["ids"])
        ix = [lookup[v] for v in d["ids"]]
        return {key: vals[ix] for key, vals in x.items()}

    d["motion"] = match("motion.npz")["features"]
    a = match("models/" + test + "_compact.npz")
    assert np.allclose(d["centers"] - 2, a["times"] - a["times"][:, 4:5])
    assert np.array_equal(a["hit1"], a["top5"][:, :, 0] == a["targets"][:, None])
    return d, a


def resample(classes):
    keys, ix = np.unique(classes, return_inverse=True)
    n = len(keys)
    b = np.random.default_rng(927).multinomial(n, np.ones(n) / n, 5000)[:, ix]
    return b / b.sum(1, keepdims=True)


def interval(b, w):
    return [float(w.mean()), *np.percentile(b @ w, [2.5, 97.5]).tolist()]


def evaluate(d, a, weights, focus, comparisons=None):
    classes = d["category"]
    scores = {}
    values = {}
    for key, p in weights.items():
        assert np.allclose(p.sum(1), 1)
        stats = {}
        for metric in ("hit1", "hit5", "p_true"):
            stats[metric] = (a[metric][:, : p.shape[1]] * p).sum(axis=1)
        stats["nll"] = (
            -np.log(np.clip(a["p_true"][:, : p.shape[1]], 1e-30, 1.0)) * p
        ).sum(1)
        scores[key] = {k: float(x.mean()) for k, x in stats.items()}
        scores[key]["macro_top1"] = float(
            np.mean([stats["hit1"][classes == c].mean() for c in np.unique(classes)])
        )
        values[key] = stats["hit1"]
    draws = resample(classes)
    diffs = {}
    for k in comparisons or values:
        if k != focus:
            diffs[k] = interval(draws, values[focus] - values[k])
    return {
        "clips": len(classes),
        "classes": len(set(classes)),
        "arms": scores,
        "focus": focus,
        "top1_delta": diffs,
    }


def choices(d, a):
    selection = policies(d)
    delays = d["action"].copy()
    finite = np.isfinite(delays)
    delays[finite] = np.minimum(4, delays[finite] + 0.5)
    selection["delay_half"] = mark_weights(delays, d["centers"])[0]
    selection["confidence"] = maximum(a["confidence"][:, :9])
    selection["gold_class_peak"] = maximum(a["p_true"][:, :9])
    selection["any_hit_oracle"] = maximum(a["hit1"][:, :9])
    selection["uniform4"] = np.tile(np.eye(10)[9], (len(d["ids"]), 1))
    return selection


def study(name):
    d, a = load(name)
    all_scores = evaluate(d, a, choices(d, a), "action4")
    mask = np.isfinite(d["action"]).any(1)
    subset = {k: v[mask].copy() for k, v in d.items()}
    subset["action"][~np.isfinite(subset["action"])] = np.nan
    submodel = {k: v[mask] for k, v in a.items()}
    selected = choices(subset, submodel)
    relevant = [
        "action4",
        "center",
        "uniform_random",
        "uniform4",
        "prior4",
        "ddm",
        "csn",
        "diff",
        "motion",
        "confidence",
    ]
    return {
        "all": all_scores,
        "marked_only": evaluate(
            subset, submodel, {k: selected[k] for k in relevant}, "action4"
        ),
    }


if __name__ == "__main__":
    print(json.dumps({name: study(name) for name in ("r3d", "mvit")}, indent=2))
