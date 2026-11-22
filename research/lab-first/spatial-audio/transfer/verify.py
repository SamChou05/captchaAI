"""Compare human pointing with stereo cues on the matched study trials."""

import json
from pathlib import Path

import numpy as np
from common import DIRECTIONS, angle

BOUND = np.sin(np.deg2rad(15))


def masks(d):
    q = DIRECTIONS[d["index"]]
    eligibility = {}
    outcomes = {}
    for name, axis in [("front_back", 0), ("side", 1), ("above_below", 2)]:
        eligible = abs(q[:, axis]) >= BOUND
        eligibility[name] = eligible
        result = {}
        for arm in ["human", "dictionary", "unseen", "neighbors"]:
            signed = d[arm][:, axis] * np.sign(q[:, axis])
            result[arm] = signed > 1e-9
        if name == "side":
            for arm in ["itd", "ild"]:
                result[arm] = q[:, axis] * d[arm] > 0
        outcomes[name] = result
    eligibility["45"] = np.ones(len(q), bool)
    outcomes["45"] = {
        k: angle(q, d[k]) < 45.0 for k in ["human", "dictionary", "unseen", "neighbors"]
    }
    return eligibility, outcomes


def bootstrap(person, locations):
    rng = np.random.default_rng(99314)
    n = 4000
    people, a = np.unique(person, return_inverse=True)
    directions, b = np.unique(locations, return_inverse=True)

    def sample(num):
        return rng.multinomial(num, np.ones(num) / num, size=n)

    w = sample(len(people))[:, a] * sample(len(directions))[:, b]
    return w / w.sum(axis=1, keepdims=True).clip(1)


def diff(x, w):
    return np.array([x.mean(), *np.quantile(w @ x, [0.025, 0.975])]).round(5).tolist()


def main():
    d = np.load("trials.npz")
    eligible, results = masks(d)
    out = {}
    for name, s in results.items():
        use = eligible[name]
        w = bootstrap(d["person"][use], d["index"][use])
        elapsed = d["elapsed"]
        timed = use & np.isfinite(elapsed)
        first = use & (d["position"] == 0)
        human = s["human"]
        hard = use & ~s["unseen"]
        difficult = use & ~s["neighbors"]
        out[name] = {
            "trials": int(use.sum()),
            "passes": {k: int(v[use].sum()) for k, v in s.items()},
            "person_minus_automatic": {
                k: diff(human[use].astype(float) - v[use], w)
                for k, v in s.items()
                if k != "human"
            },
            "first_in_condition": [int(first.sum()), int(human[first].sum())],
            "timed": int(timed.sum()),
            "pass_in_5s": int((human & timed & (elapsed <= 5)).sum()),
            "pass_in_10s": int((human & timed & (elapsed <= 10)).sum()),
            "median_interval": float(np.median(elapsed[timed])),
            "median_source_duration": float(np.median(d["duration"][use])),
            "unseen_head_model_misses": int(hard.sum()),
            "pass_on_misses": {k: int(v[hard].sum()) for k, v in s.items()},
            "neighbor_misses": int(difficult.sum()),
            "pass_on_neighbor_misses": {
                k: int(v[difficult].sum()) for k, v in s.items()
            },
        }
    Path("verification.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
