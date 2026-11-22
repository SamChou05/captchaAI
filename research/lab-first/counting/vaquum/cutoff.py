"""Estimate one external cutoff, from independent ratings of each quantifier."""

import hashlib
import json
import sys

import numpy as np

from fetch import ROOT, records


def fold(value):
    return int(hashlib.sha256(("vaquum11|" + str(value)).encode()).hexdigest(), 16) % 5


def inputs():
    imgs = records("images")
    rows = records("human_ratings")
    key = {r["img_name"]: i for i, r in enumerate(imgs)}
    lookup = {k: np.array([r[k] for r in imgs]) for k in imgs[0]}
    lookup["count"] = lookup["count"].astype(int)
    votes = {}
    for term in ["a few", "few", "many"]:
        selected = [r for r in rows if r["quantifier"] == term]
        votes[term] = (
            np.array([key[r["img_name"]] for r in selected]),
            np.array([int(r["participant"]) for r in selected]),
            np.array([float(r["value"]) for r in selected]),
        )
    return lookup, votes


def mean(inp):
    i, _, y = inp
    return np.bincount(i, weights=y) / np.bincount(i)


def switching(count, delta, weights=None):
    # delta = fewer minus many. Pick k such that counts < k use the former.
    totals = np.bincount(
        count, weights=delta if weights is None else delta * weights, minlength=101
    )
    return int(np.argmax(np.r_[0, totals[2:]].cumsum()) + 2)


def estimate(name):
    src, labels = inputs()
    count = src["count"]
    p = mean(labels[name])
    q = mean(labels["many"])
    diff = p - q
    cut = switching(count, diff)
    obj = src["object"]
    _, group = np.unique(obj, return_inverse=True)
    k = group.max() + 1
    cov = np.array([fold(v) for v in obj])
    rng = np.random.default_rng(359)
    by_object = []
    by_person = []
    for _ in range(5000):
        w = rng.multinomial(k, np.ones(k) / k)
        by_object.append(switching(count, diff, w[group]))
        w = rng.multinomial(203, np.ones(203) / 203)

        # Use original per-image denominators to preserve image weighting
        # in expectation while resampling participant IDs.
        def sample(data, w=w):
            i, u, y = data
            return np.bincount(i, weights=(y - 50) * w[u]) / np.bincount(i)

        by_person.append(
            switching(count, sample(labels[name]) - sample(labels["many"]))
        )
    per = [switching(count[cov != j], diff[cov != j]) for j in range(5)]
    curve = {}
    for lo in range(2, 101, 3):
        flag = (count >= lo) & (count <= lo + 2)
        curve[str(lo)] = {
            name: p[flag].mean(),
            "many": q[flag].mean(),
            "n": int(sum(flag)),
        }
    source = {
        s: switching(count[src["dataset"] == s], diff[src["dataset"] == s])
        for s in np.unique(src["dataset"])
    }
    return {
        "first_many": cut,
        "cutoff_held_object_folds": per,
        "object_bootstrap95": np.quantile(by_object, [0.025, 0.975]).tolist(),
        "rater_bootstrap95": np.quantile(by_person, [0.025, 0.975]).tolist(),
        "by_source": source,
        "curve": curve,
    }


if __name__ == "__main__":
    report = {s: estimate(s) for s in ["a few", "few"]}
    file = ROOT / "cutoff.json"
    if "--check" in sys.argv:
        assert report == json.loads(file.read_text())
    else:
        file.write_text(json.dumps(report, indent=2) + "\n")
    for k, d in report.items():
        print(k, {s: v for s, v in d.items() if s != "curve"})
