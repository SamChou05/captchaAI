"""Compare ordinal judgments and Synchformer on known injected offsets."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from analyze import interval
from fetch import records
from known_data import trials

EXTRA = ["sync", "sync_short", "cosine", "cosine_short"]


def scores(p):
    p = np.asarray(p)
    grid = np.arange(-10, 11) / 5
    return np.array([-p @ abs(grid), p[10], -abs(grid[p.argmax()]), -abs(p @ grid)])


def data():
    outputs = {
        r["id"]: {int(k): scores(v) for k, v in r["scores"].items()}
        for r in records("temporal.jsonl")
    }
    edges = {
        r["id"]: {int(k): np.array(v) for k, v in r["scores"].items()}
        for r in records("edges.jsonl")
    }
    additional = {
        r["id"]: {int(k): np.array(v) for k, v in r["scores"].items()}
        for r in records("knownsync.jsonl")
    }
    rows = []
    for r in trials():
        if r["id"] not in outputs or r["id"] not in additional:
            continue
        sync = additional[r["id"]]
        diff = sync[r["d1"]] - sync[r["d2"]]
        y = outputs[r["id"]]
        mean, pzero, mode, mean_abs = y[r["d1"]] - y[r["d2"]]
        e = edges[r["id"]]
        lead, tail = e[r["d1"]] - e[r["d2"]]
        rows.append(
            {
                **r,
                **dict(zip(EXTRA, diff, strict=True)),
                "mean": mean,
                "pzero": pzero,
                "mode": mode,
                "avg": mean_abs,
                "lead": lead,
                "tail": tail,
            }
        )
    return pd.DataFrame(rows)


def prediction(d, confirm=False):
    d["label"] = (d.d1.abs() < d.d2.abs()).astype(int)
    d["gap"] = d.s1 - d.s2
    d["human"] = np.sign(d.gap)
    d["fold"] = d.id.map(lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16) % 5)
    fields = ["mean", "pzero", "mode", "avg"]
    if confirm:
        ids = sorted(set(d.id), key=lambda x: hashlib.sha256(x.encode()).hexdigest())
        held = [d.id.isin(ids[48:])]
    else:
        held = [d.fold == fold for fold in range(5)]
    for test in held:
        edge = ["lead", "tail"]
        for name, cols in [
            ("auto", fields),
            ("plus", fields + ["human"]),
            ("all_av", fields + EXTRA),
            ("all_av_one", fields + EXTRA + ["human"]),
            ("edge", edge),
            ("combined", fields + EXTRA + edge),
            ("combined_one", fields + EXTRA + edge + ["human"]),
        ]:
            # Differences only, symmetric under swapping the two members.
            scale = StandardScaler(with_mean=False).fit(d.loc[~test, cols])
            clf = LogisticRegression(fit_intercept=False, C=1).fit(
                scale.transform(d.loc[~test, cols]), d.loc[~test, "label"]
            )
            d.loc[test, name] = clf.decision_function(
                scale.transform(d.loc[test, cols])
            )
    return d[held[0]] if confirm else d


def report(d):
    truth = 2 * d.label - 1
    perf = {}
    for name in [
        "human",
        "mean",
        "mode",
        "pzero",
        "auto",
        "plus",
        *EXTRA,
        "all_av",
        "all_av_one",
        "edge",
        "combined",
        "combined_one",
    ]:
        correct = np.sign(d[name]) * truth
        perf[name] = pd.Series(0.5 + 0.5 * correct.to_numpy(), index=d.id)
    return {
        "sources": d.id.nunique(),
        "units": d.unit.nunique(),
        "ratings": len(d),
        "people": d.worker.nunique(),
        "human_ties": float((d.human == 0).mean()),
        "accuracy": {k: float(v.mean()) for k, v in perf.items()},
        "human_minus_machine": interval(perf["human"] - perf["auto"]),
        "gain_of_one": interval(perf["plus"] - perf["auto"]),
        "gain_over_all_av": interval(perf["all_av_one"] - perf["all_av"]),
        "gain_with_edges": interval(perf["combined_one"] - perf["combined"]),
    }


if __name__ == "__main__":
    d = prediction(data())
    low = np.minimum(abs(d.d1), abs(d.d2))
    high = np.maximum(abs(d.d1), abs(d.d2))
    ids = sorted(set(d.id), key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    results = {"all": report(d)}
    if len(ids) > 48:
        results["initial48"] = report(d[d.id.isin(ids[:48])])
        results["added48"] = report(prediction(data(), confirm=True))
    for name, test in [
        ("within250", high <= 250),
        ("within125", high <= 125),
        ("near_far", (low <= 125) & (high >= 500)),
        ("same_direction", d.d1 * d.d2 > 0),
    ]:
        if test.any():
            results[name] = report(d[test])
    Path("known.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
