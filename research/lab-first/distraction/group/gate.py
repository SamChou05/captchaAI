"""Does one true bit help a location ranker when the editor already knows the first selection?"""

import json
from pathlib import Path

import numpy as np

import ranker
from feature import Factory
from inputs import Data, index
from stats import Sample
from teachers import read


def weights(d, i, loc, c):
    t = d.target[i]
    p = d.m["id"][i]
    old = d.old[p]
    seg = d.seg["user"][i]
    others = d.seg["user"][old]
    iou = (seg & others).sum((1, 2)) / np.maximum(1, (seg | others).sum((1, 2)))
    y = np.array([d.target[k].secondary.any() for k in old], float)
    mean = y.mean()
    # Old people selecting the same first object are most relevant.
    conditional = (mean + iou @ y) / (1 + iou.sum())
    near = int(np.argmax(iou))
    x, ypos = index(loc)
    prev = np.array([d.target[k].secondary[ypos, x] for k in old], float)
    old_point = (prev.mean() + iou @ prev) / (1 + iou.sum())
    return {
        "always": 1.0,
        "bit": float(t.secondary.any()),
        "point_hit": float(t.secondary[ypos, x]),
        "conf_soft": c / 2,
        "conf_yes": float(c > 0),
        "conf_strict": float(c == 2),
        "old_mean": mean,
        "old_same": conditional,
        "old_nearest": y[near],
        "old_point": old_point,
    }


def strata(w):
    c = w["conf_soft"]
    y = w["old_same"]
    return (c * 2).astype(int) * 3 + np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))


def draw_weights(draw, table, rng):
    weights = {k: v[draw] for k, v in table.items()}
    weights["shuffle"] = rng.permutation(weights["bit"])
    groups = strata(weights)
    w = weights["bit"].copy()
    for k in np.unique(groups):
        w[groups == k] = rng.permutation(w[groups == k])
    weights["similar_shuffle"] = w
    return weights


def fit(d, f, draws=100):
    teacher = read("train")["codex"]
    stats = []
    bits = []
    for i in d.training:
        pt, c = teacher[i]
        bits.append(weights(d, i, pt, c))
        valid = d.valid[i][d.columns(i)]
        z = f.user(i)
        y = ranker.gaussian(d.candidates[d.photo(i)], pt).astype("float32")
        if valid.any():
            z -= z[valid].mean(0)
        z *= valid[:, None]
        a = max(1, valid.sum())
        stats.append((z.T @ z / a, z.T @ y / a))
    gram, rhs = map(np.stack, zip(*stats))
    weight = {k: np.array([v[k] for v in bits]) for k in bits[0]}
    rng = np.random.default_rng(77221)
    width = gram.shape[1]
    folds = []
    for sets in ranker.folds(d, draws):
        g = gram[sets].sum(1, dtype=np.float64)
        b = []
        for draw in sets:
            w = draw_weights(draw, weight, rng)
            b.append(rhs[draw].T @ np.stack(list(w.values()), 1))
        b = np.stack(b)
        names = []
        coef = []
        for setting in ["cold", "history"]:
            ids = f.view(setting + "_full")
            a = g[:, ids][:, :, ids]
            diag = np.arange(len(ids))
            a[:, diag, diag] += np.maximum(1e-7, a[:, diag, diag] * 10 / 128)
            beta = np.linalg.solve(a, b[:, ids])
            values = np.zeros((width, len(w), draws), dtype="float32")
            values[ids] = beta.transpose(1, 2, 0)
            names.extend(setting + "_" + k for k in w)
            coef.append(values)
        folds.append(np.concatenate(coef, axis=1))
    return ranker.Model(np.stack(folds), names, draws), {
        k: float(v.mean()) for k, v in weight.items()
    }


def run():
    d = Data()
    f = Factory(d)
    model, prev = fit(d, f)
    preds = ranker.evaluate(d, f, model)["sam"]
    sample = Sample(d, d.eval)
    pairs = []
    for setting in ["cold", "history"]:
        bit = setting + "_bit"
        pairs.extend((bit, k) for k in preds if k.startswith(setting) and k != bit)
    return dict(weights=prev, metrics=sample.summary(preds, pairs))


if __name__ == "__main__":
    Path("gate.json").write_text(json.dumps(run(), indent=2, ensure_ascii=False) + "\n")
