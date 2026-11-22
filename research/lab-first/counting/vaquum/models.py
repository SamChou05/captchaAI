"""Common rating, feature and disjoint-split utilities for VAQUUM."""

import gzip
import json

import numpy as np
from scipy.special import softmax

from cutoff import fold, inputs
from fetch import ROOT, records

QUANT = ["a few", "many", "few"]


def read_qwen():
    path = ROOT / "qwen.jsonl"
    s = (
        path.read_text()
        if path.exists()
        else gzip.decompress((ROOT / "qwen.jsonl.gz").read_bytes()).decode()
    )
    a = list(map(json.loads, s.splitlines()))
    d = {r["image"]: r for r in a}
    assert len(d) == len(a)
    return d


def count_judgments(count):
    rows = json.loads((ROOT / "count_qwen.json").read_text())
    return {
        q: softmax([rows[str(c)][q] for c in count], axis=1) @ np.linspace(0, 100, 10)
        for q in QUANT
    }


def image_features():
    data, ratings = inputs()
    names = data["img_name"]
    meta = {}
    for r in records("human_ratings"):
        size = float(r["size_norm"]) if r["size_norm"] else 200.0
        prop = (float(r["segmentation"]), size)
        assert meta.setdefault(r["img_name"], prop) == prop
    area, norm = np.array([meta[x] for x in names]).T
    qwen = read_qwen()
    assert set(qwen) == set(names)
    n = data["count"].astype(float)
    t = np.log2(n)
    rbf = np.exp(-0.5 * (t[:, None] - np.arange(1, 8)) ** 2)
    simple = np.column_stack((np.ones(len(n)), (t - 4) / 2, rbf))
    preds = {}
    for q in QUANT:
        p = softmax(np.array([qwen[k][q] for k in names]), axis=1)
        preds[q] = p @ np.linspace(0, 100, 10)
    v = np.stack([(preds[q] - 50) / 50 for q in QUANT], axis=1)
    z = np.stack([2 * area, (norm - 200) / 80], axis=1)
    return (
        data,
        ratings,
        preds,
        {
            "count": simple,
            "cv": np.column_stack([simple, v]),
            "rich": np.column_stack([simple, v, z]),
        },
    )


def learn(x, y):
    """Regularized regression toward the neutral midpoint, unit ridge penalty."""
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - 50))


def predict(x, coef):
    return np.clip(50 + x @ coef, 0, 100)


def folds(category, person):
    obj = np.array([fold(a) for a in category])
    usr = np.array([fold(str(a)) for a in person])
    for i in range(5):
        for j in range(5):
            train = (obj != i) & (usr != j)
            test = (obj == i) & (usr == j)
            assert np.any(train) and np.any(test)
            yield train, test


def error(p, y):
    delta = p - y
    return np.stack([delta * delta, np.abs(delta)], axis=-1)


def boot(object_id, people, n=2500):
    rng = np.random.default_rng(1987)
    factors = []
    for grouping in [object_id, people]:
        unique, idx = np.unique(grouping, return_inverse=True)
        k = len(unique)
        values = rng.multinomial(k, np.ones(k) / k, n)
        factors.append(values.astype(np.float32)[:, idx])
    out = factors[0] * factors[1]
    return out / out.sum(1, keepdims=True)


def summarize(obj, person, values, pairs):
    names = list(values)
    table = np.stack([values[k] for k in names], axis=1)
    avg = table.mean(0)
    avg[:, 0] = np.sqrt(avg[:, 0])
    b = boot(obj, person)
    rmse = np.sqrt((b @ table[:, :, 0].astype(np.float32)).astype(float))
    effects = {}
    for k, l in pairs:
        j, i = names.index(k), names.index(l)
        effects[k + " minus " + l] = {
            "point": avg[j, 0] - avg[i, 0],
            "ci95": np.quantile(rmse[:, j] - rmse[:, i], [0.025, 0.975]).tolist(),
        }
    return {
        "ratings": len(person),
        "objects": len(set(obj)),
        "people": len(set(person)),
        "means": {
            k: {"rmse": p[0], "mae": p[1]} for k, p in zip(names, avg, strict=True)
        },
        "delta_rmse": effects,
    }


def save(path, report, check):
    file = ROOT / path
    if check:

        def compare(src, result):
            if isinstance(src, dict):
                assert set(src) == set(result)
                for k, v in src.items():
                    compare(v, result[k])
            else:
                np.testing.assert_allclose(src, result, rtol=1e-5, atol=1e-4)

        compare(json.loads(file.read_text()), report)
    else:
        file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
