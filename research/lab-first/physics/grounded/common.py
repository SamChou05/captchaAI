"""Data, train/test role separation and statistics for new human ratings."""

import json
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

AXES = ["PTV", "persistence", "SA"]
DRAWS = 200
TEACHERS = ("phyjudge", "qwen")
MODEL_NAMES = (*TEACHERS, "codex")


def read(filename):
    return json.loads(Path(filename).read_text())


def scores(filename):
    data = {}
    for line in Path(filename).read_text().splitlines():
        row = json.loads(line)
        assert row["id"] not in data
        p = np.array([row["scores"][k]["probs"] for k in AXES])
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
        data[row["id"]] = p
    return data


def add_readers(rows):
    ids = [i for p in read("order.json") for i in p]
    assert len(set(ids)) == len(rows) and set(ids) == {r["id"] for r in rows}
    for name in ("answers", "replicate"):
        pairs = Path("reader", name + ".txt").read_text().splitlines()
        assert len(pairs) * 2 == len(ids) and all(
            len(line) == 6 and set(line) <= set("12345") for line in pairs
        )
        scores = np.array([list(map(float, s)) for s in pairs]).reshape(-1, 3)
        lookup = dict(zip(ids, scores))
        for r in rows:
            r[name] = lookup[r["id"]]
    for r in rows:
        s = np.stack([r["answers"], r["replicate"]])
        r["codex"] = s.mean(0)
        r["codex_pos"] = (s >= 4).mean(0)


def load(mode="all", src="frozen.npz"):
    rows = read("manifest.json")
    for r in rows:
        assert len(r["votes"]) >= 2
        for k, v in r["votes"].items():
            assert all(1 <= int(x) <= 5 for x in v)
            r["votes"][k] = np.array(v, dtype=float)
    if mode == "people":
        return rows
    ids = [r["id"] for r in rows]
    add_readers(rows)
    for name in TEACHERS:
        values = scores(name + ".jsonl")
        assert set(values) == set(ids)
        for r in rows:
            probs = values[r["id"]]
            r[name] = probs @ np.arange(1, 6.0)
            r[name + "_pos"] = probs[:, 3:].sum(axis=1)
    with np.load(src) as data:
        assert list(data["ids"]) == ids
        for r, p in zip(rows, data["quality"]):
            r["quality"] = float(p)
    return rows


def splits(data):
    groups = np.array([r["group"] for r in data])
    ids = np.unique(groups)
    rng = np.random.default_rng(63140)
    rng.shuffle(ids)
    for chunk in np.array_split(ids, 5):
        test = np.isin(groups, chunk)
        forbid = set().union(
            *(set(row["votes"]) for row, flag in zip(data, test) if flag)
        )
        allowed = []
        for r, flag in zip(data, test):
            votes = {k: v for k, v in r["votes"].items() if flag or k not in forbid}
            allowed.append(votes)
        training_workers = set().union(
            *(set(v) for v, t in zip(allowed, test) if not t)
        )
        assert not training_workers.intersection(forbid)
        yield test, allowed


def bands_for(group):
    ids, index = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(63141)
    m = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=5000)[:, index]
    return m / m.sum(axis=1, keepdims=True)


def pack(value, boot):
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return [round(float(x), 5) for x in (value, lo, hi)]


def interval(weights, x):
    return pack(x.mean(), weights @ x)


def data_arrays(rows, include=True, with_codex=False):
    cols = [
        np.array([r[name] for r in rows])
        for name in TEACHERS
        if name == "qwen" or include
    ]
    if with_codex:
        cols.append(np.array([r["codex"] for r in rows]))
    cols.append(np.array([[r["quality"]] for r in rows]))
    return np.column_stack(cols)


def predict(x, y, w, tr, te):
    """Training-standardized ridge, weighting each input video equally."""
    center = np.average(x[tr], weights=w[tr], axis=0)
    z = x - center
    scale = np.sqrt(np.average(z[tr] ** 2, weights=w[tr], axis=0))
    z = z / np.maximum(scale, 1e-6)
    prior = np.average(y[tr], weights=w[tr], axis=0)
    lhs = z[tr].T * w[tr]
    coef = np.linalg.solve(lhs @ z[tr] + 10 * np.eye(x.shape[1]), lhs @ (y[tr] - prior))
    return z[te] @ coef + prior


def ordered(rows):
    ixs = []
    source = []
    target = []
    weights = []
    for i, votes in enumerate(rows):
        n = len(votes)
        for x, y in permutations(votes.values(), 2):
            ixs.append(i)
            source.append(x)
            target.append(y)
            weights.append(1 / (n * (n - 1)))
    return np.array(ixs), np.array(source), np.array(target), np.array(weights)


def aggregate(ix, w, values, n):
    total = np.zeros((n, *values.shape[1:]))
    np.add.at(total, ix, w.reshape((-1,) + (1,) * (values.ndim - 1)) * values)
    return total


def two_scores(x):
    return np.stack([x, 1.0 * (x >= 4)], axis=-1)


def metadata(rows):
    people = set().union(*(set(r["votes"]) for r in rows))
    numbers = [len(r["votes"]) for r in rows]
    total = sum(numbers)
    summary = {
        "users": len(people),
        "n": len(rows),
        "triples": total,
        "repetition": dict(Counter(numbers)),
    }
    flat = np.array([v for r in rows for v in r["votes"].values()])
    summary["ratings"] = {
        m: dict(Counter(flat[:, i].astype(int).tolist())) for i, m in enumerate(AXES)
    }
    summary["fold_audit"] = []
    for test, people in splits(rows):
        record = {
            "test_n": int(test.sum()),
            "train_clips_with_one": sum(
                (len(people[i]) >= 1) for i in np.flatnonzero(~test)
            ),
            "train_clips_with_two": sum(
                (len(people[i]) >= 2) for i in np.flatnonzero(~test)
            ),
            "train_users": len(
                set().union(*(set(people[i]) for i in np.flatnonzero(~test)))
            ),
            "test_users": len(
                set().union(*(set(people[i]) for i in np.flatnonzero(test)))
            ),
        }
        summary["fold_audit"].append(record)
    return summary
