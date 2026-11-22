"""Read the blinded answers, external model predictions and human pair decisions."""

import json
from pathlib import Path

import numpy as np

from dataset import MODELS, PAIRS

DRAWS = 200


def get(file):
    return json.loads(Path(file).read_text())


def readings(path, allowed, n):
    labels = Path(path + "/answers.txt").read_text().splitlines()
    key = get(path + "-key.json")
    assert len(key) == 99 and len(labels) == 99
    assert all(len(line) == n and set(line) <= set(allowed) for line in labels)
    return zip(key, labels)


def direct():
    out = np.full((99, 6), np.nan)
    for key, ratings in readings("direct", "LRT", 6):
        order = key["order"]
        for (s, t), rating in zip(PAIRS, ratings):
            a, b = order[s], order[t]
            k = PAIRS.index(tuple(sorted([a, b])))
            val = {"L": 1, "R": -1, "T": 0}[rating]
            out[key["case"], k] = val if a < b else -val
    assert np.isfinite(out).all()
    return out


def events():
    out = np.full((99, 4), -1, int)
    for key, ratings in readings("events", "ABCDEF", 4):
        lookup = "BADCEF" if key["flip"] else "ABCDEF"
        for k, label in zip(key["order"], ratings):
            out[key["case"], k] = lookup.index(label)
    assert np.all(out >= 0)
    return out


def scores(file):
    d = [json.loads(line) for line in Path(file + ".jsonl").read_text().splitlines()]
    assert [r["case"] for r in d] == list(range(99))
    return [v["scores"] for v in d]


def delta(x):
    return np.stack([x[:, i] - x[:, j] for i, j in PAIRS], axis=1)


def state(p):
    a, b, c, d, e, f = p.transpose(2, 0, 1)
    return {
        "order": a,
        "both": a + b + e,
        "first": a + b + e + c,
        "second": a + b + e + d,
        "count": a + b + e + 0.5 * (c + d),
        "graded": a + 0.5 * (b + c + d + e),
    }


def matrix(y):
    out = np.zeros((*y.shape[:-1], 4, 4))
    for k, (left, right) in enumerate(PAIRS):
        out[..., left, right] = y[..., k]
        out[..., right, left] = -y[..., k]
    return out


def load():
    panel = get("panel.json")
    labels = 2 * np.array([p["human"] for p in panel]) - 1
    assert set(np.unique(labels)) == {-1, 0, 1}
    x = {"codex": direct()}
    effective = events()
    indiv = scores("qwen_point")
    p = np.array([[y["actions"] for y in r] for r in indiv])
    for prefix, source in [("event", np.eye(6)[effective]), ("qevent", p)]:
        for k, v in state(source).items():
            x[prefix + "_" + k] = delta(v)
    for key in ["match", "ends"]:
        q = np.array([[v[key] for v in r] for r in indiv])
        x["qwen_" + key] = delta(q @ np.array([1.0, 0.5, 0.0]))
        x["qwen_" + key + "_both"] = delta(q[:, :, 0])
    qpair = np.array(scores("qwen_pairs"))
    assert qpair.shape == (99, 6, 2, 3)
    left = qpair[:, :, 0]
    right = qpair[:, :, 1, :][:, :, [1, 0, 2]]
    joint = (left + right) / 2
    x["qpair"] = joint[:, :, 0] - joint[:, :, 1]
    x["qpair_hard"] = np.array([1, -1, 0])[joint.argmax(axis=2)]
    q = np.array(scores("kling"))
    for i, name in enumerate(["vq", "mq", "ta"]):
        x["kling_" + name] = delta(q[:, :, i])
    x["mean"] = (x["codex"] + x["qpair"] + np.sign(x["kling_ta"])) / 3
    groups = np.array([r["actions"][1] for r in panel])
    targets = {}
    all_labels = get("all_labels.json")
    other = np.array([r["human"] for r in all_labels]).reshape(99, 3, 6)
    other[other < 0] = np.nan
    for r in panel:
        other[r["case"], r["seed"]] = np.nan
    targets["other_seeds"] = 2 * np.nanmean(other, axis=1) - 1
    mat = matrix(labels)
    left_wins = []
    r = []
    for a, b in PAIRS:
        rest = [k for k in range(4) if k not in (a, b)]
        left_wins.append(0.5 + 0.5 * mat[:, a][:, rest].mean(axis=1))
        r.append(0.5 + 0.5 * mat[:, b][:, rest].mean(axis=1))
    targets["other_rivals"] = np.stack([np.stack(left_wins, 1), np.stack(r, 1)], -1)
    info = {
        "seconds": {
            m: sorted({q[i]["seconds"] for q in indiv}) for i, m in enumerate(MODELS)
        },
        "codex_events": np.bincount(effective.ravel(), minlength=6).tolist(),
        "qwen_events": np.bincount(p.argmax(-1).ravel(), minlength=6).tolist(),
        "pair_order_agreement": float((left.argmax(-1) == right.argmax(-1)).mean()),
        "pair_original_side_mass": float(
            (left[:, :, 0].mean() + right[:, :, 1].mean()) / 2
        ),
        "pair_average_tie_mass": float(joint[:, :, 2].mean()),
    }
    return groups, labels, x, targets, info


def folds(groups):
    ids = np.unique(groups)
    np.random.default_rng(31585).shuffle(ids)
    for chunk in np.array_split(ids, 5):
        test = np.isin(groups, chunk)
        yield np.flatnonzero(~test), np.flatnonzero(test)


def design(x, identity=False, mode="all"):
    ix = delta(np.eye(4)[None, :, :])
    ix = np.broadcast_to(ix, (*x["codex"].shape, 4))
    if mode == "identity":
        return ix
    keys = [
        "codex",
        "qpair",
        "kling_ta",
        "event_graded",
        "qwen_match",
        "qevent_graded",
        "qwen_ends",
        "event_first",
        "event_second",
        "qevent_first",
        "qevent_second",
        "kling_vq",
        "kling_mq",
    ]
    X = np.stack([x[k] for k in keys], axis=-1)
    return np.concatenate([X, ix], axis=-1) if identity else X


def ridge(X, Y, te):
    scale = np.maximum(1e-8, np.sqrt((X**2).mean(axis=0)))
    x = X / scale
    coef = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[-1]), x.T @ Y)
    return (te / scale) @ coef
