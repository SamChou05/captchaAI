"""Create a minimal numeric archive, preserving respondent splits and matched arms."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

WIDTHS = [1, 2, 4]
EXTENDED = [1, 2, 4, 8]
DINO = Path(
    os.getenv("DINO_FEATURES", "/private/tmp/lab-first/confidence-tap/features110.npz")
)
HUMAN = "human.csv"
MODELS = ["vgg19", "densenet161", "resnet152", "googlenet", "alexnet"]


def photo_split(names, y):
    part = np.full(len(names), 2)
    fold = np.full(len(names), -1)
    for cat in sorted(set(y)):
        inds = np.flatnonzero(y == cat)
        idx = sorted(
            inds,
            key=lambda i: hashlib.sha256(
                ("advice-policy-88214/" + names[i]).encode()
            ).digest(),
        )
        assert len(idx) == 75
        part[idx[:30]] = 0
        part[idx[30:40]] = 1
        fold[idx[:30]] = np.arange(30) % 5
    return part, fold


def ids(values):
    def key(u):
        return hashlib.sha256(("study-role-114/" + str(u)).encode()).digest()

    ordered = sorted(set(values), key=key)
    m = {k: i for i, k in enumerate(ordered)}
    return np.array([m[v] for v in values], np.int16)


def split_workers(tab):
    wd = ids(tab.worker_id)
    src = tab[["image_name", "set"]].copy()
    src["who"] = wd
    groups = set(
        src.groupby(["image_name", "set"]).who.apply(lambda a: tuple(sorted(a)))
    )
    groups = sorted(groups)
    n = wd.max() + 1
    r = np.zeros((len(groups), n))
    for j, v in enumerate(groups):
        r[j, list(v)] = 1
    # Exactly one training and one development person in each questionnaire.
    # These constraints keep the remaining 3–5 ratings as independent evaluation.
    target = sparse.block_diag(
        (sparse.csr_matrix(r), sparse.csr_matrix(r)), format="csr"
    )
    mutex = sparse.hstack([sparse.eye(n), sparse.eye(n)])
    con = [LinearConstraint(target, 1, 1), LinearConstraint(mutex, 0, 1)]
    cost = np.random.default_rng(3383).standard_normal(2 * n) * np.tile(r.sum(0), 2)
    res = milp(cost, integrality=np.ones(2 * n), bounds=Bounds(0, 1), constraints=con)
    assert res.success
    roles = np.full(n, 2, dtype=np.int8)
    roles[res.x[:n] > 0.5] = 0
    roles[res.x[n:] > 0.5] = 1
    return wd, roles[wd]


def qwen_full(names, classes):
    vals = {
        r["id"]: r
        for r in map(json.loads, Path("qwen16.jsonl").read_text().splitlines())
    }
    assert set(vals) == set(names)
    assert all(list(classes) == v["choices"] for v in vals.values())
    return np.array([vals[k]["logits"] for k in names])


def dino(names, y, part, fold):
    f = np.load(DINO)
    index = {n: j for j, n in enumerate(f["names"])}
    x = np.array(f["v"][[index[name] for name in names]], float)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    x = x.reshape(len(x), -1)
    gram = x @ x.T
    result = np.zeros((len(x), 16))
    for k in [-1, 0, 1, 2, 3, 4]:
        seen = (part == 0) & (fold != k)
        dst = fold == k
        z = np.linalg.solve(
            gram[seen][:, seen] + np.eye(seen.sum()), np.eye(16)[y[seen]]
        )
        result[dst] = gram[dst][:, seen] @ z
    return result


def base():
    src = pd.read_csv("model.csv").set_index("image_name").sort_index()
    src = src[src.category != "knife"]
    classes = np.array(sorted(json.loads(Path("mapping.json").read_text()).keys()))
    ids = src.index.to_numpy(str)
    y = np.searchsorted(classes, src.category.to_numpy(str))
    part, fold = photo_split(ids, y)
    s = pd.read_csv("sorted.csv").set_index("image_name")
    order = np.searchsorted(classes, s.loc[ids].to_numpy(str))
    assert np.array_equal(np.sort(order), np.broadcast_to(np.arange(16), order.shape))
    ep = pd.read_csv("epoch10.csv")
    ep = ep[ep.noise_level == 110]
    logits = []
    for name in MODELS:
        q = ep[ep.model_name == name].set_index("image_name")
        scores = q.loc[ids, classes].to_numpy(float)
        if name == "vgg19":
            assert np.array_equal(scores.argmax(1), order[:, 0])
        logits.append(np.log(scores.clip(1e-12)))
    logits.append(qwen_full(ids, classes))
    logits.append(dino(ids, y, part, fold))
    model = np.stack(logits, axis=1).astype("float32")
    # Historic human answers are used exclusively on policy-training images.
    h = pd.read_csv(
        HUMAN, usecols=["image_name", "noise_level", "participant_classification"]
    )
    h = h[(h.noise_level == 110) & h.image_name.isin(ids)]
    hist = np.zeros((len(ids), 16), dtype=np.uint8)
    pi = np.searchsorted(ids, h.image_name.to_numpy(str))
    cl = np.searchsorted(classes, h.participant_classification.to_numpy(str))
    np.add.at(hist, (pi, cl), 1)
    assert np.all(hist.sum(1) > 0)
    return dict(
        ids=ids,
        classes=classes,
        gold=y,
        part=part,
        fold=fold,
        order=order,
        models=model,
        model_names=np.array(MODELS + ["qwen", "dino"]),
        history=hist,
    )


def paid(inp):
    tab = pd.read_csv("lenient.csv")
    tab = tab[tab.image_name.isin(inp["ids"]) & tab.set.isin(EXTENDED)].copy()
    assert tab.timestamp.notna().all()
    assert not tab.duplicated(["image_name", "set", "worker_id"]).any()
    wd, roles = split_workers(tab)
    label = {s: i for i, s in enumerate(inp["classes"])}
    label["none"] = 16
    clicks = np.array([label[k] for k in tab.prediction])
    item = np.searchsorted(inp["ids"], tab.image_name.to_numpy(str))
    width = tab.set.to_numpy(int)
    response = np.where(tab.is_other, 16, clicks)
    listed = (
        (inp["order"][item] == clicks[:, None])
        & (np.arange(16)[None, :] < width[:, None])
    ).any(1)
    assert np.array_equal(~listed, tab.is_other)
    return dict(
        who=wd,
        panel=roles,
        item=item.astype(np.uint16),
        width=width.astype(np.uint8),
        click=response.astype(np.uint8),
        final=clicks.astype(np.uint8),
    )


def main():
    inp = base()
    people = paid(inp)
    np.savez_compressed("inputs.npz", **inp)
    np.savez_compressed("responses.npz", **people)
    print("photos", len(inp["ids"]), "reviews", len(people["who"]))


if __name__ == "__main__":
    main()
