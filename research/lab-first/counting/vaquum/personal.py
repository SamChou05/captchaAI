"""Matched fixed personal ratings, opposite quantifiers and generic response style."""

import sys
from collections import defaultdict

import numpy as np

from cutoff import fold
from fetch import records
from linked import priority
from models import error, image_features, learn, predict, save, summarize


def fixed_anchor(allowed, term, rank, person):
    selected = np.full(person.max() + 1, -1)
    candidates = np.where(allowed & term)[0]
    order = candidates[np.argsort(rank[candidates])]
    subjects, first = np.unique(person[order], return_index=True)
    selected[subjects] = order[first]
    return selected


def calc(data, q):
    ds, _votes, _auto, features = data
    labels = [
        x
        for x in records("human_ratings")
        if x["quantifier"] in ("a few", "many", "base")
    ]
    key = {k: i for i, k in enumerate(ds["img_name"])}
    who = np.array([int(l["participant"]) for l in labels])
    image = np.array([key[l["img_name"]] for l in labels])
    cat = ds["object"][image]
    term = np.array([l["quantifier"] for l in labels])
    y = np.array([float(l["value"]) for l in labels])
    onebit = 100.0 * (y > 50)
    vals = np.stack([y, onebit], axis=1)
    score = abs(np.log2(ds["count"][image]) - 4)
    ties = [priority(k, v) for k, v in zip(image, who, strict=True)]
    rank = np.argsort(np.lexsort((ties, score)))
    terms = {"same": q, "opposite": "many" if q == "a few" else "a few", "base": "base"}
    a = np.array([fold(c) for c in cat])
    p = np.array([fold(str(s)) for s in who])
    x = features["rich"][image]
    rows = []
    weights = defaultdict(list)
    out = defaultdict(list)
    for i in range(5):
        for j in range(5):
            train = (a != i) & (p != j)
            test = (a == i) & (p == j)
            tr = train & (term == q)
            te = test & (term == q)
            before = predict(x, learn(x[tr], y[tr]))
            history = {}
            allowed = np.ones(len(y), bool)
            for k, label in terms.items():
                use = term == label
                source = fixed_anchor(train, use, rank, who)[who]
                target = fixed_anchor(~train, use, rank, who)[who]
                selected = np.where(train, source, target)
                allowed &= (selected >= 0) & (cat[selected] != cat)
                estimator = learn(x[train & use], vals[train & use])
                residual = vals[selected] - predict(x[selected], estimator)
                history[k] = residual[:, 0]
                if k == "same":
                    history["one_bit"] = residual[:, 1]
            tr &= allowed
            te &= allowed
            out["before"].extend(error(before[te], y[te]))
            for k, v in history.items():
                w = v[tr] @ (y[tr] - before[tr]) / (v[tr] @ v[tr] + 1e-8)
                weights[k].append(w)
                pred = np.clip(before[te] + w * v[te], 0, 100)
                out[k].extend(error(pred, y[te]))
            rows.extend(np.flatnonzero(te))
    return cat[rows], who[rows], out, weights


def report(groups):
    obj = np.concatenate([r[0] for r in groups])
    who = np.concatenate([r[1] for r in groups])
    scores = {k: np.concatenate([r[2][k] for r in groups]) for k in groups[0][2]}
    pairs = [(k, "before") for k in scores if k != "before"] + [
        ("same", "opposite"),
        ("same", "base"),
        ("same", "one_bit"),
    ]
    res = summarize(obj, who, scores, pairs)
    res["slopes"] = {k: np.mean([r[3][k] for r in groups]) for k in groups[0][3]}
    return res


if __name__ == "__main__":
    data = image_features()
    values = {k: calc(data, k) for k in ["a few", "many"]}
    result = {k: report([r]) for k, r in values.items()}
    result["pooled"] = report(list(values.values()))
    save("personal.json", result, "--check" in sys.argv)
    print(result["pooled"]["means"])
