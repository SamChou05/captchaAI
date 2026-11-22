"""Join approved public images, anonymous votes and independent machine probabilities."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from fetch import LEVELS
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

CLASSES = [
    "airplane",
    "bear",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "car",
    "cat",
    "chair",
    "clock",
    "dog",
    "elephant",
    "keyboard",
    "knife",
    "oven",
    "truck",
]
MODELS = ["alexnet", "densenet161", "googlenet", "resnet152", "vgg19"]
GRADES = ["low", "medium", "high"]


def hash_id(x):
    return hashlib.sha256(("confidence-v1:" + x).encode()).digest()


def index():
    with open("Behavioral.csv") as file:
        records = list(csv.DictReader(file))
    photos = {
        r["image_name"]: CLASSES.index(r["image_category"])
        for r in records
        if r["image_category"] != "knife"
    }
    people = {
        x: i
        for i, x in enumerate(sorted({r["worker_id"] for r in records}, key=hash_id))
    }
    assert len(photos) == 1125 and len(people) == 145
    names = sorted(photos)
    cases = [(v, n) for n in LEVELS for v in names]
    keys = {v: i for i, v in enumerate(cases)}
    y = np.array([photos[v] for v, n in cases])
    order = {}
    for category in np.unique(y):
        target = sorted([v for v in photos if photos[v] == category], key=hash_id)
        assert len(target) == 75
        order.update({s: j for j, s in enumerate(target)})
    position = np.array([order[v] for v, n in cases])
    split = np.digitize(position, [30, 50])
    votes = {}
    for r in records:
        k = (r["image_name"], int(r["noise_level"]))
        if k not in keys:
            continue
        i = keys[k]
        p = people[r["worker_id"]]
        choice = CLASSES.index(r["participant_classification"])
        assert (y[i] == choice) == bool(int(r["correct"]))
        row = [i, p, choice, GRADES.index(r["confidence"])]
        row.extend(
            int(r[k])
            for k in [
                "task_number",
                "classification_time",
                "confidence_time",
                "total_time",
            ]
        )
        votes.setdefault((i, p), row)
    arr = {
        "names": names,
        "photo": np.tile(np.arange(1125), len(LEVELS)),
        "noise": np.repeat(LEVELS, len(names)),
        "split": split,
        "fold": position % 3,
        "truth": y,
        "votes": np.asarray(list(votes.values()), dtype=np.int64),
    }
    logits = np.full((len(cases), 16, len(MODELS)), np.nan)
    with open("Machine.csv") as file:
        for r in csv.DictReader(file):
            k = (r["image_name"], int(r["noise_level"]))
            if k in keys:
                probs = np.array([float(r[n]) for n in CLASSES])
                assert np.isclose(probs.sum(), 1)
                assert CLASSES[probs.argmax()] == r["model_pred"]
                logits[keys[k], :, MODELS.index(r["model_name"])] = np.log(
                    probs.clip(1e-12)
                )
    assert np.isfinite(logits).all()
    arr["old_logits"] = logits.astype(np.float32)
    np.savez_compressed("source.npz", **arr)


def train_head(X, y, penalty=0.001):
    # Scores for each class use a common learned linear combination.
    n = len(X)
    matrix = X.reshape(-1, X.shape[-1])

    def obj(b):
        logits = (matrix @ b).reshape(n, 16)
        log = log_softmax(logits, axis=1)
        loss = -(y * log).sum() / n + 0.5 * penalty * np.dot(b, b)
        grad = (matrix.T @ (np.exp(log) - y).ravel()) / n + penalty * b
        return loss, grad

    res = minimize(
        obj,
        np.zeros(X.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100},
    )
    assert res.success or np.linalg.norm(res.jac) < 1e-3, res.message
    return res.x


def feature_bank(d):
    names = d["names"]
    allv = []
    for noise in LEVELS:
        src = np.load(f"features{noise}.npz")
        assert np.array_equal(names, src["names"])
        allv.append(src["v"])
    z = np.concatenate(allv).astype(np.float32)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    return z


def kernel(v, train):
    dot = (v[:, 0] @ v[train, 0].T + v[:, 1] @ v[train, 1].T) / 2
    return (dot + dot * dot) / 2


def krr(K, tr, y, ix, te):
    # K has every image as row and the reference images as columns.
    sub = np.ix_(tr[ix], ix)
    x = K[sub]
    t = K[np.ix_(te, ix)]
    mean = x.mean(0)
    xt = x - mean[None, :] - mean[:, None] + x.mean()
    kt = t - mean[None, :] - t.mean(axis=1, keepdims=True) + x.mean()
    labels = y[tr[ix]]
    coef = solve(
        xt + np.eye(len(xt), dtype=xt.dtype),
        labels - labels.mean(axis=0),
        assume_a="pos",
    )
    return kt @ coef + labels.mean(0)


def dino():
    d = np.load("source.npz")
    tr = np.flatnonzero(d["split"] == 0)
    te = np.flatnonzero(d["split"] != 0)
    truth = np.eye(16, dtype=np.float32)[d["truth"]]
    models = np.exp(d["old_logits"]).mean(axis=2)
    target = 0.75 * truth + 0.25 * models
    K = kernel(feature_bank(d), tr)
    pred = np.zeros_like(truth)
    pred[te] = krr(K, tr, target, np.arange(len(tr)), te)
    folds = d["fold"][tr]
    for k in range(3):
        test = tr[folds == k]
        pred[test] = krr(K, tr, target, np.flatnonzero(folds != k), test)
    np.save("dino.npy", pred)


def combine():
    d = np.load("source.npz")
    qwen = []
    for n in LEVELS:
        rows = {
            r["id"]: r
            for r in map(json.loads, Path(f"qwen{n}.jsonl").read_text().splitlines())
        }
        assert set(rows) == set(d["names"])
        for k in d["names"]:
            assert rows[k]["choices"] == CLASSES
            qwen.append(rows[k]["logits"])
    labels = np.eye(16)[d["truth"]]
    ref = d["split"] == 0
    inputs = np.concatenate(
        [d["old_logits"], np.load("dino.npy")[..., None], np.asarray(qwen)[..., None]],
        axis=-1,
    )
    scores = inputs - inputs.mean(axis=1, keepdims=True)
    scores /= scores[ref].std(axis=(0, 1))
    signal = (d["noise"] - 102.5) / 22.5
    x = np.concatenate([scores, scores * signal[:, None, None]], axis=-1)
    b = train_head(x[ref], labels[ref])
    ensemble = softmax(x @ b, axis=1)
    allowed = d["split"] != 2
    free = train_head(x[allowed], labels[allowed])
    # Preserve enough data to independently repeat the fitted heads.
    np.savez_compressed(
        "prepared.npz",
        **{k: d[k] for k in d if k != "old_logits"},
        machine_scores=scores.astype("float32"),
        coef=b,
        free_coef=free,
        p=ensemble.astype("float32"),
        free=softmax(x @ free, axis=1).astype("float32"),
    )


def load():
    d = dict(np.load("prepared.npz"))
    z = d["machine_scores"].astype(float)
    x = np.concatenate([z, z * ((d["noise"] - 102.5) / 22.5)[:, None, None]], axis=-1)
    p = d["p"].astype(float)
    keys = d["truth"]
    d["prob_true"] = p[np.arange(len(p)), keys]
    d["hard"] = z[:, :, 1].argmax(1) != keys
    d["miss"] = p.argmax(1) != keys
    v = d["votes"]
    d["person"] = v[:, 1]
    d["panel"] = v[:, 1] % 3
    d["idx"] = v[:, 0]
    d["passed"] = v[:, 2] == keys[d["idx"]]
    d["high"] = v[:, 3] == 2
    d["soft_features"] = x
    d["teacher"] = p
    d["free"] = d["free"].astype(float)
    d["guesses"] = {
        k: z[:, :, j].argmax(1) for j, k in enumerate([*MODELS, "dino", "qwen"])
    }
    historical = d["split"] == 0
    blind = train_head(z[historical], np.eye(16)[keys[historical]])
    d["guesses"]["blind_ensemble"] = (z @ blind).argmax(axis=1)
    d["guesses"].update(ensemble=p.argmax(1), free=d["free"].argmax(1))
    confidence = np.sort(p, axis=-1)
    true = d["prob_true"]
    bayes = p.clip(1e-12)
    votes = z.argmax(1) == keys[:, None]
    # The value model is an operator that knows the intended class. The classifying bots see only the image.
    d["features"] = np.column_stack(
        [
            np.eye(16)[keys],
            np.eye(4)[np.searchsorted(LEVELS, d["noise"])],
            true,
            true**2,
            confidence[:, -1],
            confidence[:, -1] - confidence[:, -2],
            -(bayes * np.log(bayes)).sum(axis=1),
            votes.mean(1),
            z[np.arange(len(p)), keys, :],
        ]
    )
    return d


if __name__ == "__main__":
    index()
    dino()
    combine()
