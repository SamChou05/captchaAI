"""Score novel clips/people, including the retrospective automatic-disagreement subset."""

import json
from pathlib import Path

import numpy as np

from learn import SCORES, getdata, labels


def bootstrap(ids, n=2000):
    rng = np.random.default_rng(7851)
    stimulus = ids[:, :3].astype(int)
    labels, loc = np.unique(stimulus, return_inverse=True)
    ix = loc.reshape(stimulus.shape)
    size = len(labels)
    count = rng.multinomial(size, [1 / size] * size, size=n).astype(np.float32)
    weight = count[:, ix[:, 0]] * count[:, ix[:, 1]] * count[:, ix[:, 2]]
    person, idx = np.unique(ids[:, 4], return_inverse=True)
    m = len(person)
    raters = rng.multinomial(m, [1 / m] * m, size=n).astype(np.float32)
    weight *= raters[:, idx]
    weight /= weight.sum(axis=1, keepdims=True).clip(1)
    return weight


def gains(entries, weights):
    vec = np.stack(list(entries.values()), axis=-1)
    res = weights @ vec
    vals = np.vstack([vec.mean(axis=0), np.quantile(res, [0.025, 0.975], axis=0)])
    return dict(zip(entries, vals.T.round(5).tolist()))


def contrasts(v):
    d = {}
    for name, y in v.items():
        if not name.endswith("_one_person"):
            continue
        key = name.removesuffix("one_person")
        for ref in ["ensemble", key + "ensemble", key + "auto", key + "human"]:
            d[name + "_minus_" + ref] = y - v[ref]
    return d


def accuracy(trials, scores, uncertainty=True):
    ok = {k: (p == labels(trials)).mean(axis=0) for k, p in scores.items()}
    disputed = scores["auto"][0] != scores["pose"][0]
    result = {}
    for name, mask in [("all", np.ones(len(trials), bool)), ("disputed", disputed)]:
        values = {k: v[mask] for k, v in ok.items()}
        obj = {
            "n": int(mask.sum()),
            "scores": {k: round(v.mean(), 4) for k, v in values.items()},
            "median_seconds": float(np.median(trials[mask, -1])),
        }
        if uncertainty:
            obj["gains"] = gains(contrasts(values), bootstrap(trials[mask]))
        result[name] = obj
    return result


def transfer(err):
    y = {k: v.mean(axis=0) for k, v in err.items()}
    n = len(y["auto"])
    samples = np.random.default_rng(92115).multinomial(n, [1 / n] * n, size=4000) / n
    detail = {
        "mean": {k: dict(zip(SCORES, v.mean(axis=0).round(4))) for k, v in y.items()},
        "gains": {
            key: gains(contrasts({k: -v[:, i] for k, v in y.items()}), samples)
            for i, key in enumerate(SCORES)
        },
    }
    return detail


def main():
    _rows, trials, *_ = getdata()
    current = accuracy(trials["new_test"], dict(np.load("answers.npz")))
    earlier = accuracy(trials["old_test"], dict(np.load("older.npz")), False)
    retrieval = transfer(dict(np.load("normative.npz")))
    d = {"novel": current, "earlier": earlier, "retrieval": retrieval}
    Path("results.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
