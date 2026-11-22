"""Scores and paired uncertainty for independent class and confidence judgments."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from base import GRADES, load
from fetch import LEVELS


def write(file, val):
    Path(file).write_text(json.dumps(val, indent=2, allow_nan=False) + "\n")


def weights(photo, person, donor=None):
    # Shared weight for one participant across all their records and roles.
    n = 1000
    rng = np.random.default_rng(13814)
    _, p = np.unique(photo, return_inverse=True)
    v = rng.exponential(size=(n, p.max() + 1)).astype("float32")
    u = rng.exponential(size=(n, 145)).astype("float32")
    w = v[:, p] * u[:, person]
    if donor is not None:
        w *= u[:, donor]
    return w / w.sum(axis=1, keepdims=True)


def interval(x, w, mass=None):
    z = np.array([np.average(x, weights=mass), *np.quantile(w @ x, [0.025, 0.975])])
    return z.round(6).tolist()


def subsets(d, ix, allnoise=False):
    s = {
        "all": np.ones(len(ix), bool),
        "dense_miss": d["hard"][ix],
        "ensemble_miss": d["miss"][ix],
    }
    if allnoise:
        s.update({str(n): d["noise"][ix] == n for n in LEVELS})
    return s


def verification(d):
    ix = d["idx"]
    output = {}
    for name, items in subsets(d, ix, True).items():
        pick = (d["split"][ix] == 2) & items
        loc = ix[pick]
        vote = d["votes"][pick]
        correct = d["passed"][pick]
        w = weights(d["photo"][loc], vote[:, 1])
        models = {k: v[loc] == d["truth"][loc] for k, v in d["guesses"].items()}
        early = vote[:, 4] == 1
        entry = {
            "presentations": len(np.unique(loc)),
            "photos": len(np.unique(d["photo"][loc])),
            "evaluations": len(loc),
            "people": len(np.unique(vote[:, 1])),
            "human_hits": int(correct.sum()),
            "machine_hits": {k: int(v.sum()) for k, v in models.items()},
            "human_minus_model": {
                k: interval(correct.astype(float) - v, w) for k, v in models.items()
            },
            "stage_medians_ms": np.median(vote[:, 5:8], axis=0).tolist(),
            "success_within_3_5_10s": [
                int((correct & (vote[:, 7] <= s * 1e3)).sum()) for s in [3, 5, 10]
            ],
            "first": [
                int(early.sum()),
                int(correct[early].sum()),
                float(np.median(vote[early, 7])) if early.any() else None,
            ],
            "grade_names": GRADES,
            "grade_counts": np.bincount(vote[:, 3], minlength=3).tolist(),
            "passing_grades": np.bincount(vote[correct, 3], minlength=3).tolist(),
            "median_total_ms_by_grade": [
                float(np.median(vote[vote[:, 3] == i, 7]))
                if (vote[:, 3] == i).any()
                else None
                for i in range(3)
            ],
        }
        output[name] = entry
    first = d["votes"][:, 4] == 1
    output["first_across_all_splits"] = {
        "trials": int(first.sum()),
        "hits": int(d["passed"][first].sum()),
        "stage_medians_ms": np.median(d["votes"][first, 5:8], axis=0).tolist(),
        "total_source_rows": len(d["idx"]),
    }
    return output


def ridge(x, y, test, mass=None):
    if mass is None:
        mass = np.ones(len(x))
    mean = np.average(x, weights=mass, axis=0)
    avg = np.average(y, weights=mass, axis=0)
    center = x - mean
    scale = np.sqrt(np.average(center**2, weights=mass, axis=0)).clip(0.001)
    X = center / scale
    z = X.T * mass[None]
    b = np.linalg.solve(z @ X + 16 * np.eye(X.shape[1]), z @ (y - avg))
    return ((test - mean) / scale @ b + avg).clip(0, 1)


def pairs(d, split, donor, recipient):
    case = d["idx"]
    allowed = d["split"][case] == split
    first = defaultdict(list)
    second = defaultdict(list)
    for pos in np.flatnonzero(allowed):
        if d["panel"][pos] == donor and d["passed"][pos]:
            first[case[pos]].append(pos)
        if d["panel"][pos] == recipient:
            second[case[pos]].append(pos)
    prev = []
    nxt = []
    rows = []
    for k, ds in first.items():
        rs = second[k]
        valid = [(i, j) for i in ds for j in rs if d["person"][i] != d["person"][j]]
        for i, j in valid:
            prev.append(i)
            nxt.append(j)
            rows.append(1 / len(valid) if split == 0 else 1 / len(ds))
    return np.asarray(prev), np.asarray(nxt), np.asarray(rows)


def paired(d):
    present = d["idx"]
    x = d["features"][present]
    grades = np.eye(3)[d["votes"][:, 3]]
    features = {
        "base": x,
        "grade": np.column_stack([x, grades]),
        "high": np.column_stack([x, grades[:, 2]]),
    }
    y = np.column_stack([d["passed"], d["high"] & d["passed"]]).astype(float)
    error = defaultdict(list)
    q = []
    o = []
    weights_all = []
    for history in range(3):
        old, truth, mass = pairs(d, 0, history, history)
        new, outcome, edge = pairs(d, 2, (history + 1) % 3, (history + 2) % 3)
        q.extend(new)
        o.extend(outcome)
        weights_all.extend(edge)
        for key, feat in features.items():
            pred = ridge(feat[old], y[truth], feat[new], mass)
            error[key].extend((pred - y[outcome]) ** 2)
    q = np.array(q)
    o = np.array(o)
    grades = d["votes"][q, 3]
    ix = d["idx"][q]
    summary = {}
    for group, subset in subsets(d, ix, True).items():
        mass = np.array(weights_all)[subset]
        w = weights(
            d["photo"][ix[subset]], d["person"][o[subset]], d["person"][q[subset]]
        )
        w *= mass
        w /= w.sum(1, keepdims=True)
        info = {
            "presentations": len(np.unique(ix[subset])),
            "recipient_votes": len(np.unique(o[subset])),
        }
        for ci, field in enumerate(["correct", "high_correct"]):
            e = {k: np.array(v)[subset, ci] for k, v in error.items()}
            outcome = y[o[subset], ci]
            rate = {}
            for g, label in enumerate(GRADES):
                mask = grades[subset] == g
                rate[label] = (
                    float(np.average(outcome[mask], weights=mass[mask]))
                    if mask.any()
                    else None
                )
            info[field] = {
                "by_grade": rate,
                "brier": {k: np.average(v, weights=mass) for k, v in e.items()},
                "grade_improvement": interval(e["base"] - e["grade"], w, mass),
                "high_improvement": interval(e["base"] - e["high"], w, mass),
            }
        summary[group] = info
    return summary


def main():
    d = load()
    write("verification.json", verification(d))
    write("paired.json", paired(d))


if __name__ == "__main__":
    main()
