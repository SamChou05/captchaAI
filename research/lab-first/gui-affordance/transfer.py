"""Evaluate transfer of ratings to different targets and different apps."""

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.special import expit

from evaluate import (
    ROOT,
    VOTE,
    Clusters,
    extra_loss,
    features,
    fit,
    hash_id,
    load,
    loss,
    predict,
    take,
    weight,
)
from train import CACHE, scaled

STACK = ["c", "hierarchy", "dino", "qwen", "qwen_raw"]


def data():
    d = load()
    return take(
        d,
        np.logical_and.reduce([np.isfinite(d[v]) for v in STACK])
        & (d["split"] != "train"),
    )


def score_transfer(d):
    cal = d["split"] == "eval"
    test = d["split"] == "test"
    part = np.array([hash_id("bank|" + a) % 2 == 0 for a in d["app"]])
    bank = np.flatnonzero(part & cal)
    start = np.flatnonzero(~part & cal)
    x = features(d, STACK)
    basic = features(d, ["c", "qwen_raw"])
    teacher = expit(x @ fit(x[start], d["m"][start]))
    m = d["m"][test]
    raw = d["qwen_raw"]
    rng = np.random.default_rng(7506)
    groups = defaultdict(list)
    for k in range(100):
        batch = rng.choice(bank, size=128, replace=False)
        answers = {
            "vote": rng.binomial(1, d["m"][batch]),
            "teacher": teacher[batch],
            "panel": d["m"][batch],
            "qwen": raw[batch],
        }
        groups["prior"].append(teacher[test])
        groups["qwen_raw"].append(raw[test])
        idx = np.r_[start, batch]
        for method, y in answers.items():
            beta = fit(basic[batch], y)
            groups["cold_" + method].append(expit(basic[test] @ beta))
            w = np.r_[
                np.ones(len(start)),
                np.full(len(batch), 0.2 if method != "panel" else 1.0),
            ]
            beta = fit(x[idx], np.r_[d["m"][start], y], w)
            groups["warm_" + method].append(expit(x[test] @ beta))
    preds = {k: loss(m, np.stack(v)) for k, v in groups.items()}
    result = {
        "num_bank": len(bank),
        "num_old_calibration": len(start),
        "num_test": int(test.sum()),
        "arm": {},
        "effects": {},
    }
    for k, metrics in preds.items():
        result["arm"][k] = {name: val.mean() for name, val in metrics.items()}
    pairs = [
        ("cold_vote", "cold_teacher"),
        ("cold_vote", "cold_qwen"),
        ("cold_vote", "qwen_raw"),
        ("warm_vote", "warm_teacher"),
        ("warm_vote", "prior"),
        ("warm_panel", "prior"),
        ("cold_vote", "prior"),
    ]
    clusters = Clusters(d["app"][test])
    for a, b in pairs:
        out = {}
        for key in ["accuracy", "brier"]:
            diff = preds[a][key] - preds[b][key]
            out[key] = clusters.interval(diff.mean(0))
            out[key]["across_draw_sd"] = diff.mean(1).std()
        result["effects"][a + " minus " + b] = out
    return result


def nearest():
    # Freeze the nearest match using only geometry-aware visual features.
    d = load()
    with np.load(CACHE / "dino.npz") as src:
        assert np.array_equal(d["keys"], src["keys"])
        emb = scaled(src["features"][:, 384:], d["split"] == "train")
    use = (d["split"] != "train") & np.isfinite(d["qwen"])
    subset = take(d, use)
    x = emb[use]
    records = []
    for i in range(len(x)):
        idx = np.flatnonzero(
            (subset["app"] == subset["app"][i])
            & (subset["c"] == subset["c"][i])
            & (subset["img_id"] != subset["img_id"][i])
        )
        if len(idx):
            scores = x[idx] @ x[i]
            j = idx[scores.argmax()]
            records.append(
                {
                    "target": subset["keys"][i],
                    "neighbor": subset["keys"][j],
                    "cosine": float(scores.max()),
                }
            )
    (ROOT / "neighbors.jsonl").write_text(
        "".join(json.dumps(rec) + "\n" for rec in records)
    )


def sibling(d):
    mapping = {k: i for i, k in enumerate(d["keys"])}
    recs = [json.loads(r) for r in (ROOT / "neighbors.jsonl").read_text().splitlines()]
    i = np.array([mapping[r["target"]] for r in recs])
    j = np.array([mapping[r["neighbor"]] for r in recs])
    sim = np.array([r["cosine"] for r in recs])
    assert np.all(d["app"][i] == d["app"][j]) and np.all(
        d["img_id"][i] != d["img_id"][j]
    )
    assert np.all(d["c"][i] == d["c"][j])
    m = d["m"]
    cal = d["split"] == "eval"
    p = predict(d, STACK, cal)
    # One vote for the neighbor produces a residual of V - p_neighbor.
    a, b = i[cal[i]], j[cal[i]]
    numer = (m[a] - p[a]) * (m[b] - p[b])
    denom = (m[b] - p[b]) ** 2 + m[b] * (1 - m[b])
    w = float(np.clip(numer.sum() / denom.sum(), 0, 1))
    direct = weight(d, p, cal, "human")
    out = {"calibration": len(a), "weight": w}
    for name, mask in [("all", ~cal[i]), ("below_0.9", ~cal[i] & (sim < 0.9))]:
        a, b = i[mask], j[mask]
        branch = np.column_stack([1 - m[b], m[b]])
        new = np.clip(p[a, None] + w * (VOTE - p[b, None]), 0, 1)
        scores = loss(m[a, None], new)
        old = loss(m[a], p[a])
        own = extra_loss(take(d, a), p[a], direct, "human")
        cluster = Clusters(d["app"][a])
        out[name] = {"n": len(a), "apps": cluster.n}
        for metric, val in scores.items():
            neighbor = (branch * val).sum(1)
            out[name][metric] = {
                "base": old[metric].mean(),
                "neighbor": neighbor.mean(),
                "same_item": own[metric].mean(),
                "delta": cluster.interval(neighbor - old[metric]),
            }
    return out


def main(check):
    d = data()
    result = {"batch": score_transfer(d), "sibling": sibling(d)}
    path = ROOT / "transfer.json"
    if check:
        assert result == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(result["sibling"])
    print(result["batch"]["arm"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--match", action="store_true")
    args = p.parse_args()
    if args.match:
        nearest()
    main(args.check)
