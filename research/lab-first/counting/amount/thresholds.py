"""Learn how many objects count as 'a few' from matched human or model labels."""

import argparse
import json
from collections import defaultdict

import numpy as np


def score(data, gen, budget, repeats):
    families = np.unique(data["family"])
    workers = data["workers"]
    persons = np.unique(workers)
    test = data["generator"] == gen
    raw = data["numeric"].argmax(1)
    levels = np.arange(1, 9)
    choices = np.where(
        data["yes"][:, None] < 0.5, 0, np.where(raw[:, None] <= levels, 2, 3)
    )
    q = data["qwen"].argmax(1)
    c = data["codex"].argmax(1)
    outcomes = data["answers"]
    train = data["generator"] == "imagen_d"
    by_model = defaultdict(list)
    cuts = defaultdict(list)
    rng = np.random.default_rng(31946)
    found = 0
    for _ in range(repeats * 100):
        who = rng.choice(persons, 9, replace=False)
        allowed = np.isin(workers, who)
        if allowed[test].all(axis=1).any():
            continue
        draw = (rng.random(allowed.shape) + allowed).argmax(1)
        chosen = outcomes[np.arange(len(raw)), draw]
        allfit = train & allowed.any(axis=1)
        pred = {
            s: np.zeros_like(c)
            for s in ["human", "auto_codex", "auto_qwen", "intent", "all_human"]
        }
        pred.update(codex=c, qwen=q, fixed8=choices[:, 7], fixed5=choices[:, 4])
        for f in families:
            select = test & (data["family"] == f)
            eligible = np.flatnonzero(allfit & (data["family"] != f))
            ix = rng.choice(eligible, budget, replace=False)
            for name, label in [
                ("human", chosen),
                ("auto_codex", c),
                ("auto_qwen", q),
                ("intent", data["target"]),
                ("all_human", chosen),
            ]:
                ids = eligible if name == "all_human" else ix
                quality = (choices[ids] == label[ids, None]).mean(axis=0)
                good = quality == quality.max()
                # Midpoint of the set of maximizing integral thresholds.
                best = np.flatnonzero(good)[good.sum() // 2]
                pred[name][select] = choices[select, best]
                cuts[name].append(int(levels[best]))
        for name, estimate in pred.items():
            votes = outcomes[test]
            human = ~allowed[test]
            matches = ((votes == estimate[test, None]) * human).sum(1) / human.sum(1)
            by_model[name].append(
                [matches[data["family"][test] == f].mean() for f in families]
            )
        found += 1
        if found == repeats:
            break
    assert found == repeats
    score = {k: np.mean(v, axis=0) for k, v in by_model.items()}
    draw = np.random.default_rng(751).integers(
        len(families), size=(5000, len(families))
    )
    delta = {}
    for name, item in score.items():
        diff = score["human"] - item
        delta[name] = [diff.mean(), *np.percentile(diff[draw].mean(1), [2.5, 97.5])]
    return {
        "agreement": {s: m.mean() for s, m in score.items()},
        "human_minus": delta,
        "mean_threshold": {s: np.mean(v) for s, v in cuts.items()},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source")
    opt = ap.parse_args()
    with np.load(opt.source) as file:
        d = dict(file)
    print(
        json.dumps(
            {
                g: {n: score(d, g, n, 100) for n in [8, 32]}
                for g in ["muse_b", "dalle_3"]
            },
            indent=2,
        )
    )
