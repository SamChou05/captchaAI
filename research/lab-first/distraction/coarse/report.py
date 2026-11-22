"""Paired photo-level intervals and crossed-photo/worker sensitivity."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import boot, interval

ARMS = [
    "base",
    "human",
    "pseudo",
    "region",
    "copy",
    "history_raw",
    "history_smooth",
    "key_estimate",
    "model_mean",
    "constrained_model",
    "late_blind",
    "late_standing",
]


def report(r, selection):
    ix = r["photo"][selection]
    w = r["weight"][selection]
    if not len(ix):
        return None
    n = len(r["ids"])
    denominator = np.bincount(ix, weights=w, minlength=n)
    v = {k: np.bincount(ix, weights=r[k][selection] * w, minlength=n) for k in ARMS}
    mass = denominator.sum()
    draws = boot(n)
    result = {
        "photos": len(set(ix)),
        "weighted_queries": mass,
        "change_region": np.average(r["changed_region"][selection], weights=w),
        "hit": {k: a.sum() / mass for k, a in v.items()},
        "human_minus": {
            k: interval(v["human"] - a, denominator, draws)
            for k, a in v.items()
            if k != "human"
        },
    }
    return result


def crossed(r, selection):
    # Independently vary occurrence of a photo and each of its visitors/evaluators.
    draw = boot(len(r["ids"]))
    q = {k: v[selection] for k, v in r.items() if k != "ids"}
    _, src = np.unique(q["visitor"], return_inverse=True)
    _, dst = np.unique(q["target"], return_inverse=True)
    rng = np.random.default_rng(723)
    scores = []
    controls = ["base", "pseudo", "region", "history_smooth"]
    delta = np.column_stack([q["human"] - q[k] for k in controls])
    for k in range(0, len(draw), 32):
        p = draw[k : k + 32, q["photo"]]
        a = rng.exponential(size=(len(p), max(src) + 1))[:, src]
        b = rng.exponential(size=(len(p), max(dst) + 1))[:, dst]
        mass = q["weight"][None, :] * p * a * b
        scores.extend((mass @ delta) / mass.sum(1, keepdims=True))
    return dict(
        zip(
            controls, np.percentile(scores, [2.5, 97.5], axis=0).T.tolist(), strict=True
        )
    )


def analyze(r, ids):
    r["ids"] = ids
    index = {k: i for i, k in enumerate(ids)}
    r["photo"] = np.array([index[t] for t in r["id"]])
    table = {}
    for name, rich in [("early", False), ("extra_history", True)]:
        use = r["rich"] == rich
        out = {
            "all": report(r, use),
            "nonblank_target": report(r, use & r["nonblank"]),
            "several_regions": report(r, use & r["multiple"]),
        }
        for subset in ("high_cal", "high_nonempty"):
            out[subset] = report(r, use & r[subset])
        out["crossed_intervals"] = crossed(r, use)
        table[name] = out
    return table


if __name__ == "__main__":
    print(
        json.dumps(
            analyze(dict(np.load("outcomes.npz")), np.load("automatic.npz")["ids"]),
            indent=2,
        )
    )
