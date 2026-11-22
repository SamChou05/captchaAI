"""Fit similarity metrics and transfer to novel people and videos."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SCORES = ["joint", "cooperation", "communicating"]
BUDGETS = (32, 256, 2048)
DRAWS = 20


def getdata():
    rows = json.loads(Path("items.json").read_text())
    ix = {r["id"]: i for i, r in enumerate(rows)}
    trials = dict(np.load("trials.npz"))
    for d in trials.values():
        d[:, :3] = np.vectorize(lambda x: ix[int(x)])(d[:, :3])
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    test = np.setdiff1d(np.arange(len(rows)), train)
    raw = {}
    for k in ["pose", "text", "vision"]:
        raw.update(dict(np.load(k + ".npz")))
    target = np.array([[np.mean(r["ratings"][k]) for k in SCORES] for r in rows])
    return rows, trials, raw, train, test, target


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def norm(x, ix):
    v = x[ix]
    return (x - v.mean(axis=0)) / np.maximum(v.std(axis=0), 1e-5)


def scale(x, train):
    i, j = np.triu_indices(len(train), k=1)
    return norm(x, (train[i], train[j]))


def basis(features, train):
    normalized = {}
    for k, v in features.items():
        x = np.where(np.isfinite(v), v, np.nanmean(v[train], axis=0))
        if k not in ["vision", "auto", "human"]:
            x = norm(x, train).clip(-5, 5)
        normalized[k] = unit(x)
    sim = {k: scale(x @ x.T, train) for k, x in normalized.items()}
    poses = ["social", "body", "motion", "distance"]
    sim["pose"] = np.mean([sim[k] for k in poses], axis=0)
    sim["ensemble"] = 0.5 * sim["auto"] + 0.25 * (sim["pose"] + sim["vision"])
    small = np.stack([sim[k] for k in ["auto", "vision", *poses]], axis=-1)
    projections = []
    for components in [["auto"], ["vision"], poses]:
        x = np.column_stack([normalized[k] for k in components])
        x = x - x[train].mean(axis=0)
        _, _, vt = np.linalg.svd(x[train], full_matrices=False)
        projections.append(norm(x @ vt[:6].T, train))
    p = np.column_stack(projections)
    dif = p[:, None, :] - p[None, :, :]
    i, j = np.triu_indices(p.shape[1])
    quadr = scale(dif[:, :, i] * dif[:, :, j], train)
    # Balance the entire quadratic expansion against the six direct features.
    rich = np.concatenate([small, quadr * np.sqrt(6 / len(i))], axis=-1)
    return sim, small, rich


def matrices(trials):
    ids = trials[:, :3].astype(int)
    return ids[:, [1, 0, 0]], ids[:, [2, 2, 1]]


def labels(trials):
    return trials[:, 3].astype(int)


def group(trials):
    by = defaultdict(list)
    for r in trials:
        by[tuple(map(int, r[:3]))].append(r)
    return list(by.values())


def knn_error(sim, truth, train, test):
    # input sim is (training methods, test videos, training videos)
    neighbors = train[np.argsort(-sim, axis=-1)[:, :, :5]]
    avg = truth[neighbors].mean(axis=2)
    return np.abs(avg - truth[test][None, :, :])


def score():
    _, trials, raw, train, test, truth = getdata()
    sim, small, rich = basis(raw, train)
    grouped = group(trials["train"])
    choices = np.array([g[0] for g in grouped])
    ix = matrices(choices)
    targets = trials["new_test"]
    it = matrices(targets)
    io = matrices(trials["old_test"])
    cross = np.ix_(test, train)
    sources = ["one_person", "auto", "ensemble", "human"]
    automatic = np.stack(
        [s[ix].argmax(axis=-1) for s in [sim[k] for k in sources[1:]]], axis=1
    )
    rng = np.random.default_rng(77918)
    feat = {}
    for kind, k in [("small", small), ("rich", rich)]:
        x = k[ix]
        x = x - x.mean(axis=1, keepdims=True)
        feat[kind] = (x, k[it], k[io], k[cross])
    scores = defaultdict(list)
    old = defaultdict(list)
    error = defaultdict(list)
    for name, value in sim.items():
        scores[name].append(value[it].argmax(axis=-1))
        old[name].append(value[io].argmax(axis=-1))
        error[name].append(knn_error(value[cross][None], truth, train, test)[0])

    hard = sim["auto"][ix].argmax(axis=1) != sim["pose"][ix].argmax(axis=1)
    for source, pool in [
        ("all", np.arange(len(choices))),
        ("disputed", np.flatnonzero(hard)),
    ]:
        for draw in range(DRAWS):
            item = rng.permutation(pool)[: max(BUDGETS)]
            labels_draw = [grouped[i][rng.integers(len(grouped[i]))][3] for i in item]
            y = np.column_stack([labels_draw, automatic[item]]).astype(int)
            y = np.eye(3, dtype=np.float32)[y].transpose(0, 2, 1) - 1 / 3
            for n in BUDGETS:
                for kind, (x, xt, xo, xn) in feat.items():
                    subset = x[item[:n]].reshape(-1, x.shape[-1])
                    lhs = subset.T @ subset + 0.1 * len(subset) * np.eye(
                        subset.shape[-1], dtype=np.float32
                    )
                    w = np.linalg.solve(lhs, subset.T @ y[:n].reshape(len(subset), -1))

                    def select(x, w=w):
                        pred = (x.reshape(-1, len(w)) @ w).reshape(
                            *x.shape[:-1], len(sources)
                        )
                        return np.moveaxis(pred, -1, 0)

                    cs = select(xt).argmax(axis=-1)
                    cs_old = select(xo).argmax(axis=-1)
                    err = knn_error(select(xn), truth, train, test)
                    for j, l in enumerate(sources):
                        key = f"{source}_{kind}_{n}_{l}"
                        scores[key].append(cs[j])
                        old[key].append(cs_old[j])
                        error[key].append(err[j])
    return trials, scores, old, error, train, test


if __name__ == "__main__":
    tri, ans, old, err, _, _ = score()
    np.savez_compressed(
        "answers.npz", **{k: np.array(v, dtype=np.int8) for k, v in ans.items()}
    )
    np.savez_compressed(
        "older.npz", **{k: np.array(v, dtype=np.int8) for k, v in old.items()}
    )
    np.savez_compressed("normative.npz", **err)
