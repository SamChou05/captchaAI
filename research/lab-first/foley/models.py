"""Match outputs to actual waveforms and learn a held-out expert panel predictor."""

import json
import sys
from itertools import combinations

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax

from common import ROOT, read, records


def indexed(name):
    return {r["name"]: r for r in read(ROOT / name)}


def data():
    rows = records()
    labels = {}
    for k in ["expert", "non_expert"]:
        ids = sorted({a for r in rows for a in r[k]})
        labels[k] = np.array(
            [
                [
                    [r[k].get(a, {}).get(f, np.nan) for f in ("fit", "quality")]
                    for a in ids
                ]
                for r in rows
            ]
        )
    aes = indexed("aes.jsonl")
    clap = indexed("clap.jsonl")
    omni = indexed("omni.jsonl")
    keys = [r["name"] for r in rows]
    values = {}
    for k in [
        "CE",
        "CU",
        "PC",
        "PQ",
        "level",
        "dynamics",
        "brightness",
        "silence",
        "compression",
    ]:
        values[k] = np.array([aes[name][k] for name in keys])
    values["clap"] = np.array([clap[name]["clap"] for name in keys])
    for t in ["fit", "quality"]:
        s = np.array([omni[n][t] for n in keys])
        values["qwen_" + t] = softmax(s, axis=1) @ np.arange(1, 11)
    system = np.array([r["system"] for r in rows])
    factors = np.stack([system == s for s in sorted(set(system))], axis=1)
    arr = np.column_stack([*values.values(), factors])
    embedding = np.load(ROOT / "embeddings.npz")
    assert list(embedding["names"]) == keys
    emb = embedding["features"].astype(float)
    signals = {"compact": arr, "gram": 5 * emb @ emb.T, "system": factors}
    ids = np.array([r["prompt"] for r in rows])
    family = np.array([r["family"] for r in rows])
    return values, signals, labels, ids, family, system


def pairs(ids):
    return np.array(
        [p for i in np.unique(ids) for p in combinations(np.flatnonzero(ids == i), 2)]
    ).T


def standardize(x, train):
    return (x - x[train].mean(0)) / np.maximum(0.001, x[train].std(0))


def fit(s, y, train, test, which="rich"):
    x = standardize(s["system"] if which == "system" else s["compact"], train)
    mean = y[train].mean(0)
    if which == "rich":
        gram = s["gram"]
        kernel = x[train] @ x[train].T + gram[np.ix_(train, train)]
        maps = x[test] @ x[train].T + gram[np.ix_(test, train)]
        beta = solve(kernel + np.eye(len(kernel)), y[train] - mean, assume_a="pos")
        out = mean + maps @ beta
    else:
        beta = np.linalg.solve(
            x[train].T @ x[train] + np.eye(x.shape[1]), x[train].T @ (y[train] - mean)
        )
        out = mean + x[test] @ beta
    return np.clip(out, 1, 10)


def crossfit(problem):
    v, s, l, ids, family, _system = problem
    teacher = l["expert"].mean(1)
    raw = {
        "clap": np.column_stack([v["clap"], v["clap"]]),
        "aes": np.column_stack([v["PQ"], v["PQ"]]),
        "qwen": np.column_stack([v["qwen_fit"], v["qwen_quality"]]),
    }
    groups = sorted(set(family))
    task = np.array([groups.index(k) for k in family])
    for j, key in enumerate(groups):
        old = (ids == family) & (task != j)
        target = task == j
        assert not set(family[old]) & set(family[target])
        full = {}
        for name in ["rich", "compact", "system"]:
            pred = np.full_like(teacher, np.nan)
            pred[target] = fit(s, teacher, old, target, name)
            if name == "rich":
                for i in range(5):
                    take = old & (task % 5 == i)
                    tr = old & ~take
                    pred[take] = fit(s, teacher, tr, take, name)
            full[name] = pred
        yield key, old, target, {**full, **raw}


def save(name, r):
    file = ROOT / name
    if "--check" in sys.argv:

        def check(a, b):
            if isinstance(a, dict):
                assert a.keys() == b.keys()
                for k in a:
                    check(a[k], b[k])
            elif a is None or isinstance(a, str):
                assert a == b
            else:
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)

        check(r, json.loads(file.read_text()))
    else:
        file.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")


def interval(a, sqrt=False, b=None):
    a = np.array(a)
    n = len(a)
    indices = np.random.default_rng(1501).integers(0, n, size=(5000, n))
    if not sqrt:
        point = a.mean()
        diff = a[indices].mean(1)
    else:
        b = np.array(b)
        point = np.sqrt(a.mean()) - np.sqrt(b.mean())
        diff = np.sqrt(a[indices].mean(1)) - np.sqrt(b[indices].mean(1))
    return {"point": float(point), "ci95": np.quantile(diff, [0.025, 0.975]).tolist()}
