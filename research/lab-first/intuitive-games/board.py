"""Shared move features and player/design-disjoint folds."""

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from extract import SIM
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax


def make_case(s):
    b = np.asarray(s["board"])
    cells = np.flatnonzero(b.ravel() == 0)
    ix = {v: i for i, v in enumerate(cells)}
    target = ix[s["cell"]]
    xy = np.array(np.unravel_index(cells, b.shape)).T
    center = (np.array(b.shape) - 1) / 2
    dist = np.linalg.norm(xy - center, axis=1)
    middle = dist == np.linalg.norm(center - np.round(center))
    side = abs(xy - center) == center
    vec = (xy - center) / np.maximum(center, 0.5)
    nearby = []
    for owner in (s["player"], 3 - s["player"]):
        loc = np.argwhere(b == owner)
        touch = np.abs(xy[:, None] - loc).max(2) <= 1
        nearby.append(touch.sum(axis=-1))
    uniform = np.ones(len(xy)) / len(xy)
    scores = {k: np.array(s[k]) for k in SIM}
    assert all(len(v) == len(xy) and np.isclose(v.sum(), 1) for v in scores.values())
    logs = np.stack(
        [np.log(0.95 * v + 0.05 * uniform) for v in scores.values()], axis=1
    )
    scores["uniform"] = uniform
    scores["prior"] = np.exp(logs[:, 0])
    peaks = dist == dist.min()
    scores["center"] = (uniform + peaks / peaks.sum()) / 2
    feats = np.column_stack(
        [logs, middle, side.all(1), side.any(1), vec, abs(vec), np.exp(-dist), *nearby]
    )
    clicks = [np.array([ix.get(t, -1) for t in picks]) for _, picks, _ in s["watch"]]
    assert not any((c < 0).any() for c in clicks)
    return feats - feats.mean(0), scores, target, clicks


def read():
    with gzip.open("states.json.gz") as file:
        states = json.load(file)
    d = {
        k: np.asarray([s[k] for s in states])
        for k in ("game", "match", "pair", "turn", "person")
    }
    rules = {int(k): v for k, v in json.loads(Path("rules.json").read_text()).items()}
    n = len(states)
    v = []
    scores = []
    y = np.zeros(n, dtype=int)
    clicks = []
    for i, s in enumerate(states):
        f, p, y[i], c = make_case(s)
        v.append(f)
        scores.append(p)
        clicks.append(c)
    x = np.zeros((n, 100, v[0].shape[-1]), dtype=np.float32)
    base = {k: np.zeros((n, 100), np.float32) for k in scores[0]}
    size = np.array([len(t) for t in v])
    for i, row in enumerate(v):
        x[i, : len(row)] = row
        for k, a in base.items():
            a[i, : len(row)] = scores[i][k]
    valid = base["uniform"] > 0
    prior = np.log(base["prior"].clip(1e-12))
    prior[~valid] = -1e5
    d.update(
        x=x,
        probs=base,
        prior=prior,
        y=y,
        watch=clicks,
        has_watch=np.array(list(map(bool, clicks))),
        size=size,
        seconds=np.array([s["seconds"] for s in states], dtype=float),
    )
    shapes = {i: tuple(sorted(a["shape"])) for i, a in rules.items()}
    sizes = Counter(v for i, v in shapes.items() if i != 1)
    count = np.zeros(5)
    group = {}
    for k in sorted(sizes, key=lambda s: (-sizes[s], s)):
        fold = count.argmin()
        count[fold] += sizes[k]
        group[k] = fold
    d["fold"] = np.array([group[shapes[i]] for i in d["game"]])
    return d


def folds(d):
    for block in range(5):
        for p in range(3):
            same = d["pair"] % 3 == p
            shape = d["fold"] == block
            novel = d["game"] != 1
            hist = np.flatnonzero((~novel) & (~same) & (~shape) & (d["turn"] == 0))
            test = np.flatnonzero(novel & same & shape)
            train = np.flatnonzero(novel & ~same & ~shape)
            assert not set(d["person"][test]) & set(d["person"][train])
            assert not set(d["game"][test]) & set(d["game"][train])
            yield train, test, hist


def fit(d, tr, label=None, temperature=False):
    vector = d["x"]
    if len(tr) == 0:
        return np.zeros(vector.shape[-1])
    k = d["size"][tr].max()
    base = d["prior"][tr, :k]
    x = vector[tr, :k].astype(np.float64)
    if temperature:
        x = x[:, :, :1].copy()
    if label is None:
        label = np.eye(100)[d["y"][tr]]
    truth = label[:, :k]
    flat = x.reshape(-1, x.shape[-1])
    goal = truth.ravel() @ flat / len(tr)

    def obj(b):
        log = log_softmax((flat @ b).reshape(truth.shape) + base, axis=1)
        loss = -(truth * log).sum() / len(tr) + 0.025 * b @ b
        grad = flat.T @ np.exp(log).ravel() / len(tr) - goal + 0.05 * b
        return loss, grad

    res = minimize(
        obj, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B", options={"maxiter": 80}
    )
    assert res.success or np.linalg.norm(res.jac) < 1e-3, res.message
    w = res.x
    return np.pad(w, (0, vector.shape[-1] - len(w)))


def predict(d, test, b):
    x = d["x"][test]
    return softmax(d["prior"][test] + x @ b, axis=1)


def metrics(p, y):
    val = p[np.arange(len(y)), y]
    selected = np.isclose(p, p.max(axis=1, keepdims=True), atol=1e-8, rtol=1e-6)
    hit = selected[np.arange(len(y)), y] / selected.sum(axis=1)
    return np.stack(
        [-np.log(val.clip(1e-12)), (p * p).sum(axis=1) - 2 * val + 1, hit], axis=1
    )


def weight(d, ix):
    # Each design equally, then matches within design, then moves within match.
    ids = d["match"][ix]
    _unique, first, inv = np.unique(ids, return_index=True, return_inverse=True)
    nmove = np.bincount(inv)
    games = d["game"][ix[first]]
    arenas = d["pair"][ix[first]]
    g, gid = np.unique(games, return_inverse=True)
    rng = np.random.default_rng(63712)

    def sample(n):
        return np.vstack([np.ones(n), rng.exponential(size=(1000, n))])

    design = sample(len(g))[:, gid]
    within = sample(arenas.max() + 1)[:, arenas]
    for k in range(len(g)):
        sel = gid == k
        within[:, sel] /= within[:, sel].sum(1, keepdims=True)
    w = within * design
    w /= w.sum(1, keepdims=True)
    return (w[:, inv] / nmove[inv]).astype(np.float32)


def summarize(d, ix, stats, comp):
    w = weight(d, ix)
    v = np.stack([v[ix] for v in stats.values()], axis=1)
    values = (w @ v.reshape(len(ix), -1)).reshape(len(w), len(stats), 3)
    lookup = dict(zip(stats, np.moveaxis(values, 1, 0)))
    comparison = {}
    for key, arms in comp.items():
        out = {}
        for k in arms:
            if key == k:
                continue
            delta = lookup[key] - lookup[k]
            out[k] = (
                np.vstack([delta[0], np.quantile(delta[1:], [0.025, 0.975], axis=0)])
                .T.round(5)
                .tolist()
            )
        comparison[key] = out
    return {
        "positions": len(ix),
        "matches": len(np.unique(d["match"][ix])),
        "designs": len(np.unique(d["game"][ix])),
        "values": {k: z[0].round(6).tolist() for k, z in lookup.items()},
        "delta": comparison,
    }
