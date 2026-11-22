"""Fit an out-of-fold listener distribution to E-VOC task 3."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, softmax


def normalize(text):
    return re.sub("[^a-z]", "", text.lower())


def load_data(folder, blanks):
    rows = list(csv.DictReader((folder / "evoc.csv").open()))
    items = defaultdict(dict)
    meta = {}
    tasks = defaultdict(set)
    for row in rows:
        who = row["Annotator ID"]
        clip = row["audio_path"].removeprefix("data/task3_emphasis/")
        tasks[who].add(clip)
        meta[clip] = row
        words = [normalize(w) for w in row["Sentence"].split()]
        assert len(set(words)) == 6
        raw = row["Annotation"]
        if raw in ["", "No word emphasized", "Unclear"]:
            answer = 6 if raw or blanks else -1
        else:
            answer = words.index(normalize(raw))
        if who in items[clip]:
            items[clip][who] = -1  # exclude all repeat rows for this person and clip
        else:
            items[clip][who] = answer

    # The remaining assignment panels are connected components by clip overlap.
    cross_panel = max(tasks, key=lambda w: len(tasks[w]))
    assert len(tasks.pop(cross_panel)) == 1080
    panels = []
    while tasks:
        person = min(tasks)
        group = tasks.pop(person)
        while True:
            hits = [person for person, subset in tasks.items() if group & subset]
            if not hits:
                break
            for person in hits:
                group.update(tasks.pop(person))
        panels.append(group)
    assert sorted(map(len, panels)) == [360] * 4

    ids = sorted(
        clip
        for clip in items
        if normalize(meta[clip]["Ground Truth"])
        in [normalize(w) for w in meta[clip]["Sentence"].split()]
    )
    assert len(ids) == 1434
    panel, counts, target, models, sentences = [], [], [], [], []
    for clip in ids:
        panel.append(next(i for i, p in enumerate(panels) if clip in p))
        vals = [
            vote
            for who, vote in items[clip].items()
            if who != cross_panel and vote >= 0
        ]
        counts.append(np.bincount(vals, minlength=7))
        row = meta[clip]
        sentence = row["Sentence"]
        sentences.append(sentence)
        target.append(
            [normalize(w) for w in sentence.split()].index(
                normalize(row["Ground Truth"])
            )
        )
        models.append(row["Model"])
    return {
        "ids": np.array(ids),
        "panel": np.array(panel),
        "counts": np.array(counts),
        "target": np.array(target),
        "models": np.array(models),
        "sentences": np.array(sentences),
    }


def inputs(folder, data, generalist):
    whi = {r["clip"]: r for r in map(json.loads, (folder / "whistress.jsonl").open())}
    empha = {
        r["clip"]: r for r in map(json.loads, (folder / "emphaclass.jsonl").open())
    }
    ids = data["ids"]
    w = np.array([whi[i]["scores"] for i in ids])
    duration = np.array([whi[i]["seconds"] for i in ids])
    aligned = np.array([empha[i]["words"] for i in ids])
    confidence = np.array(
        [
            (empha[i]["ctc_score"] if empha[i]["ctc_score"] is not None else -2.0)
            for i in ids
        ]
    )
    data.update(
        whi=w.argmax(axis=1), empha=aligned[:, :, 0].argmax(axis=1), duration=duration
    )
    n = len(ids)
    pos = np.broadcast_to(np.eye(7), (n, 7, 7))
    features = [pos]

    def word_score(a):
        features.append(np.pad(a, ((0, 0), (0, 1)))[:, :, None])

    def other_score(a):
        features.append(pos[:, :, -1:] * a[:, None, None])

    word_score(w)
    word_score(softmax(w, axis=1))
    for ix in range(4):
        word_score(aligned[:, :, ix])
    word_score(np.log(1e-6 + aligned[:, :, 4]))
    word_score(
        np.array(
            [[len(normalize(word)) for word in s.split()] for s in data["sentences"]]
        )
    )
    for a in [
        w.max(axis=1),
        w.std(axis=1),
        aligned[:, :, 0].max(axis=1),
        confidence,
        np.log(duration),
    ]:
        other_score(a)
    if generalist:
        readings = {r["key"]: r for r in map(json.loads, generalist.open())}
        raw = np.array([readings[i]["probs"] for i in ids])
        assert raw.shape == (n, 8)
        g = np.column_stack((raw[:, :6], raw[:, 6:].sum(axis=1)))
        data["gemma"] = raw[:, :6].argmax(axis=1)
        features.extend([g[:, :, None], np.log(g[:, :, None] + 1e-8)])
    blind = np.concatenate(features, axis=2)
    intended = np.eye(7)[data["target"]]
    for model in np.unique(data["models"]):
        indicator = (data["models"] == model).astype(float)
        features.append((intended * indicator[:, None])[:, :, None])
        other_score(indicator)
    return blind, np.concatenate(features, axis=2)


def fit_predict(x, y, test):
    # The shared Dirichlet concentration estimates how much extra information
    # each fresh listener contributes after the acoustic models.
    scale = x.std(axis=(0, 1)).clip(1e-6)
    x = x / scale
    n, d, p = x.shape
    flat = np.ascontiguousarray(x.reshape(-1, p))
    counts = y.sum(axis=1)

    def objective(theta):
        concentration = np.exp(theta[-1])
        probs = softmax((flat @ theta[:-1]).reshape(n, d), axis=1)
        alpha = concentration * probs
        ll = gammaln(concentration) - gammaln(concentration + counts)
        ll += (gammaln(alpha + y) - gammaln(alpha)).sum(1)
        scaled = alpha * (digamma(alpha + y) - digamma(alpha))
        grad_logits = scaled - probs * scaled.sum(axis=1, keepdims=True)
        grad_c = scaled.sum(axis=1) + concentration * (
            digamma(concentration) - digamma(concentration + counts)
        )
        gradient = np.r_[flat.T @ grad_logits.ravel(), grad_c.sum()]
        loss = -ll.mean() + 0.005 * np.dot(theta[:-1], theta[:-1])
        return loss, -gradient / n + np.r_[0.01 * theta[:-1], 0.0]

    result = minimize(
        objective,
        np.r_[np.zeros(p), 2.0],
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * p + [(-3, 9)],
        options={"maxiter": 300, "ftol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return np.exp(result.x[-1]) * softmax((test / scale) @ result.x[:-1], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "data",
        type=Path,
        help="Directory with evoc.csv, whistress.jsonl and emphaclass.jsonl",
    )
    ap.add_argument("out", type=Path)
    ap.add_argument("--generalist", type=Path)
    ap.add_argument("--blanks", action="store_true")
    args = ap.parse_args()
    data = load_data(args.data, args.blanks)
    n = len(data["ids"])
    for label, x in zip(["blind", "lab"], inputs(args.data, data, args.generalist)):
        result = np.full((n, 7), np.nan)
        assert np.isfinite(x).all()
        for sentence in np.unique(data["sentences"]):
            same_sentence = data["sentences"] == sentence
            for panel in range(4):
                same_panel = data["panel"] == panel
                train = ~same_sentence & ~same_panel
                test = same_sentence & same_panel
                result[test] = fit_predict(x[train], data["counts"][train], x[test])
        assert np.isfinite(result).all() and result.min() > 0
        data[label] = result
    np.savez_compressed(args.out, **data)


if __name__ == "__main__":
    main()
