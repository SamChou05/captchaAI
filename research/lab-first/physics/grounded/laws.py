"""Estimate whether law-specific ratings add signal beyond the specialist trained for that law."""

import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from common import bands_for, data_arrays, interval, predict, splits, two_scores
from onsite import MEASURES, losses


def data(rows):
    people = json.load(gzip.open("laws.json.gz", "rt"))
    judge = {
        r["id"]: r["scores"]
        for r in map(json.loads, Path("laws_phyjudge.jsonl").read_text().splitlines())
    }
    assert set(judge) == set(people) == {r["id"] for r in rows}
    cases = []
    for i, r in enumerate(rows):
        key = r["id"]
        all_laws = {k for labels in people[key].values() for k in labels}
        for law in sorted(all_laws):
            values = {u: v[law] for u, v in people[key].items() if law in v}
            if len(values) < 2:
                continue
            p = np.array(judge[key][law]["probs"])
            assert abs(p.sum() - 1) < 1e-5
            cases.append((i, law, values, np.array([p @ np.arange(1, 6), p[3:].sum()])))
    return cases


def analysis(rows):
    cases = data(rows)
    names = sorted(set(v[1] for v in cases))
    ids = np.array([v[0] for v in cases])
    law = np.array([names.index(v[1]) for v in cases])
    prior = np.stack([v[3] for v in cases])
    eye = np.eye(len(names))[law]
    model = data_arrays(rows, with_codex=True)
    many = np.c_[prior, eye, model[ids]]
    chosen = np.zeros(len(cases), bool)
    summary = {}
    for test, allowed in splits(rows):
        ix = []
        people = []
        target = []
        weights = []
        for j, (i, _, values, _) in enumerate(cases):
            rr = [v for u, v in values.items() if u in allowed[i]]
            pairs = list(itertools.permutations(rr, 2))
            for x, y in pairs:
                ix.append(j)
                people.append(x)
                target.append(y)
                weights.append(1.0 / len(pairs))
        idx = np.array(ix)
        te = test[ids[idx]]
        tr = ~te
        w = np.array(weights)
        src = two_scores(np.array(people))
        y = two_scores(np.array(target))
        pred = {"human": src[te], "teacher": prior[idx[te]]}
        for m, x in [("specialist", np.c_[prior, eye]), ("full", many)]:
            pred[m] = predict(x[idx], y, w, tr, te)
            pred[m + "_human"] = predict(np.c_[x[idx], src[:, 0]], y, w, tr, te)
            pred[m + "_bit"] = predict(np.c_[x[idx], src[:, 1]], y, w, tr, te)
        for name, p in pred.items():
            step = losses(p, y[te])
            if name not in summary:
                summary[name] = np.zeros((len(cases), len(MEASURES)))
            np.add.at(summary[name], idx[te], w[te, None] * step)
        # Estimate historical inter-rater agreement per law; shrink toward 0.5 with 10 cases.
        denom = np.bincount(law[idx[tr]], weights=w[tr], minlength=len(names))
        wins = np.bincount(
            law[idx[tr]], weights=w[tr] * (src[tr, 1] == y[tr, 1]), minlength=len(names)
        )
        reliable = (wins + 5) / (denom + 10)
        for i in np.flatnonzero(test):
            options = np.flatnonzero(ids == i)
            if len(options):
                chosen[options[np.argmax(reliable[law[options]])]] = True
    group = np.array([rows[i]["group"] for i in ids])
    result = {}
    splits_ = {name: law == idx for idx, name in enumerate(names)}
    splits_.update(all=np.ones(len(ids), bool), highest_agreement=chosen)
    for key, take in splits_.items():
        band = bands_for(group[take])
        item = {
            "n": int(take.sum()),
            "prompts": len(set(group[take])),
            "mean": {
                k: dict(zip(MEASURES, v[take].mean(axis=0).round(5)))
                for k, v in summary.items()
            },
        }
        for a, b in [
            ("human", "teacher"),
            ("full_human", "full"),
            ("full_bit", "full"),
            ("specialist_human", "specialist"),
        ]:
            d = summary[a][take] - summary[b][take]
            item[a + "_minus_" + b] = {
                name: interval(band, col) for name, col in zip(MEASURES, d.T)
            }
        result[key] = item
    return result
