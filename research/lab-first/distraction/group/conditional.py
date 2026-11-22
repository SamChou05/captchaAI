"""Predict whether a second mark exists given a known first selection."""

import json
from pathlib import Path

import numpy as np

from autofit import projection
from feature import Factory
from gate import weights
from inputs import Data, index
from ranker import folds
from stats import Sample
from teachers import read


def features(d, f, name, rows, history):
    people = read(name)
    x = []
    bit = []
    for i in rows:
        point, conf = people["codex"][i]
        q, _ = people["qwen"][i]
        w = weights(d, i, point, conf)
        a = d.xy[i]
        j = d.photo(i)
        x1, y1 = index(a)
        x2, y2 = index(point)
        b = f.photo(j)
        eligible = d.valid[i][d.columns(i)]
        second = b["static"][eligible, 0]
        scores = [
            conf / 2.0,
            d.opt["confidence"][j] / 2.0,
            np.linalg.norm(point - q),
            np.linalg.norm(point - a),
            np.linalg.norm(a - 0.5),
            np.linalg.norm(point - 0.5),
            d.seg["user"][i].mean(),
            d.dense[j, y1 // 4, x1 // 4, 0],
            d.dense[j, y2 // 4, x2 // 4, 0],
            float(second.max()) if len(second) else 0.0,
        ]
        if history:
            scores.extend(
                w[k] for k in ["old_mean", "old_same", "old_nearest", "old_point"]
            )
        x.append(scores)
        bit.append([w[k] for k in ["bit", "old_mean", "old_same", "conf_soft"]])
    return np.array(x), np.array(bit)


def compare(d, f, history):
    src, label = features(d, f, "train", d.training, history)
    dst, target = features(d, f, "test", d.reading, history)
    part = np.array([d.fold[d.m["id"][i]] for i in d.reading])
    out = np.zeros((100, len(part), 4))
    for k, sets in enumerate(folds(d, 100)):
        for j, ix in enumerate(sets):
            out[j, part == k] = projection(src[ix], dst[part == k]) @ label[ix]
    y = target[:, 0]
    scores = {
        n: out[:, :, j]
        for j, n in enumerate(["new_bit", "old_mean", "old_same", "codex_soft"])
    }
    scores["direct"] = target[:, 3][None]
    if history:
        scores["historical_bit"] = target[:, 2][None]
    brier = {k: ((v.clip(0, 1) - y) ** 2).mean(0) for k, v in scores.items()}
    sample = Sample(d, d.reading)
    effects = {}
    for k in brier:
        if k == "new_bit":
            continue
        v = brier["new_bit"] - brier[k]
        effects[k] = {
            name: [float(x) / 100 for x in vals]
            for name, vals in [("photo", sample.band(v)), ("joint", sample.joint(v))]
        }
    return dict(
        prevalence=y.mean(),
        brier={k: v.mean() for k, v in brier.items()},
        effects=effects,
    )


def run():
    d = Data()
    f = Factory(d)
    return dict(new_photo=compare(d, f, False), history=compare(d, f, True))


if __name__ == "__main__":
    Path("conditional.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
