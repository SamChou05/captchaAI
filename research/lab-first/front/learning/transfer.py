"""Train a frozen-feature orientation head from four views labeled via one front choice."""

import argparse
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components


def image_groups(d):
    x = d["x"]
    sim = (x.reshape(-1, x.shape[-1]) @ x.reshape(-1, x.shape[-1]).T).reshape(
        len(x), 4, len(x), 4
    )
    score = sim.max(3).mean(1)
    links = (score > 0.95) | (d["author"][:, None] == d["author"])
    return connected_components(links, directed=False)[1]


def folds(d, by):
    group = image_groups(d)
    names = group if by == "creator" else d["category"]
    codes = np.unique(names)
    rng = np.random.default_rng(731)
    rng.shuffle(codes)
    for part in np.array_split(codes, 5):
        test = np.isin(names, part)
        train = ~np.isin(group, group[test]) & ~test
        yield np.flatnonzero(train), np.flatnonzero(test)


def encoding(d):
    order = d["order"]
    # Relative poses only. No original candidate index is a feature.
    angles = (order[:, None, :] - order[:, :, None]) % 4
    bank = np.eye(4)[angles]
    labels = {}
    for name in [
        "curated",
        "cano",
        "orient",
        "joint",
        "codex",
        "template",
        "offset",
        "curated_template",
        "automatic_template",
    ]:
        if name in d:
            labels[name] = bank[np.arange(len(order)), d[name]]
    labels["soft"] = np.einsum("nc,ncvk->nvk", d["base"], bank)
    return labels, bank


def correctness(d, score, label, options, ids):
    actual = options.argmax(-1)[np.arange(len(ids)), d[label][ids]]
    exact = (score.argmax(-1) == actual[:, None, :]).mean(-1)
    best = np.einsum("nsvk,ncvk->nsc", score, options).argmax(-1)
    return np.stack([exact, best == d[label][ids, None]], axis=-1)


def compare(d, kernel, by, n, repeats):
    labels, options = encoding(d)
    names = list(labels)
    size = len(d["x"])
    targets = np.stack(list(labels.values()), axis=2).reshape(4 * size, 4 * len(names))
    views = np.arange(4 * size).reshape(size, 4)
    outcomes = {
        k: np.zeros((size, len(names), 2)) for k in ["curated", "cano"] if k in d
    }
    for f, (pool, ids) in enumerate(folds(d, by)):
        rng = np.random.default_rng(81245 + f)
        assert len(pool) >= n
        for _ in range(repeats):
            selected = rng.choice(pool, n, replace=False)
            tr = views[selected].ravel()
            q = kernel[np.ix_(tr, tr)] + 0.05 * np.eye(len(tr))
            w = cho_solve(cho_factor(q), targets[tr])
            raw = kernel[np.ix_(views[ids].ravel(), tr)] @ w
            score = raw.reshape(len(ids), 4, len(names), 4).transpose(0, 2, 1, 3)
            for label, values in outcomes.items():
                values[ids] += correctness(d, score, label, options[ids], ids) / repeats
    return {
        key: summary(arr, key, names, d["category"]) for key, arr in outcomes.items()
    }


def summary(arr, label, names, category):
    group, index = np.unique(category, return_inverse=True)
    n = len(group)
    weights = np.bincount(index)
    picks = np.random.default_rng(1674).integers(n, size=(5000, n))
    avg = arr.mean(0)
    own = names.index(label)
    result = {}
    for i, key in enumerate(names):
        delta = arr[:, own] - arr[:, i]
        by = np.array([np.bincount(index, weights=v) for v in delta.T])
        bs = by[:, picks].sum(-1) / weights[picks].sum(-1)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=1)
        result[key] = {
            "view": avg[i, 0],
            "front": avg[i, 1],
            "reference_minus_view": [delta[:, 0].mean(), lo[0], hi[0]],
            "reference_minus_front": [delta[:, 1].mean(), lo[1], hi[1]],
        }
    return result


def run(d, repeats):
    if "cano" in d and np.any(d["cano"] < 0):
        del d["cano"]
    x = d["x"].reshape(-1, d["x"].shape[-1]).astype(float)
    kernel = np.exp(2 * x @ x.T - 2)
    methods = [
        "curated",
        "cano",
        "orient",
        "orient_constrained",
        "joint",
        "codex",
        "template",
        "offset",
        "curated_template",
        "automatic_template",
    ]
    match = {
        target: {key: int(sum(d[key] == d[target])) for key in methods if key in d}
        for target in ["curated", "cano"]
        if target in d
    }
    result = {
        "objects": len(d["id"]),
        "groups": len(np.unique(image_groups(d))),
        "hits": match,
    }
    for by in ["creator", "category"]:
        result[by] = {str(n): compare(d, kernel, by, n, repeats) for n in [8, 32, 64]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--draws", type=int, default=32)
    opt = parser.parse_args()
    with np.load(opt.file) as d:
        print(json.dumps(run(dict(d), opt.draws), indent=2))
