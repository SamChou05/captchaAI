"""Compare smaller and larger label budgets with geometry and historical play."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from board import fit, folds, metrics, predict, read, summarize
from scipy.special import softmax


def heuristic(d):
    with gzip.open("states.json.gz") as f:
        states = json.load(f)
    center = np.zeros_like(d["prior"])
    local = np.zeros_like(center)
    for i, s in enumerate(states):
        b = np.asarray(s["board"])
        pos = np.argwhere(b == 0)
        r = np.linalg.norm(pos - (np.array(b.shape) - 1) * 0.5, axis=1)
        peak = r == r.min()
        center[i, : len(r)] = (peak / peak.sum() + softmax(-r) + 1 / len(r)) / 3
        contact = np.abs(pos[:, None] - np.argwhere(b)).max(axis=-1) <= 1
        v = 0.2 + contact.sum(axis=1)
        local[i, : len(r)] = v / v.sum()
    local = 0.5 * (local + d["probs"]["intuitive"])
    return {"radial": center, "neighbor": local}


def main():
    d = read()
    labels = d["y"]
    stats = defaultdict(lambda: np.zeros((len(labels), 3)))
    h = heuristic(d)
    for k, z in h.items():
        stats[k] = metrics(z, labels)
    base = np.where(d["turn"][:, None] == 0, h["radial"], h["neighbor"])
    warm = {**d, "prior": np.where(base > 0, np.log(base.clip(1e-12)), -1e5)}
    stats["heuristic"] = metrics(base, labels)
    rng = np.random.default_rng(8320)
    lengths = np.bincount(d["match"])
    comp = {}
    for tr, te, _ in folds(d):
        openings = tr[d["turn"][tr] == 0]
        historic = openings[d["pair"][openings] % 2 == 0]
        new = openings[d["pair"][openings] % 2 == 1]
        assert min(len(new), len(historic)) >= 128
        for _ in range(10):
            source = rng.choice(historic, 128, replace=False)
            bought = rng.choice(new, 128, replace=False)
            watch = tr[d["has_watch"][tr]]
            ids = rng.choice(watch, min(128, len(watch)), replace=False)
            first = np.array(
                [s[rng.integers(len(s))] for s in (d["watch"][i] for i in ids)]
            )
            draw = first[np.arange(len(ids)), rng.integers(5, size=len(ids))]
            W = {
                "watch_one": fit(d, ids, np.eye(100)[draw]),
                "watch_first": fit(d, ids, np.eye(100)[first[:, 0]]),
            }
            W["warm_watch"] = fit(warm, ids, np.eye(100)[first[:, 0]])
            comp["warm_watch"] = ["heuristic"]
            comp["watch_first"] = ["watch_one", "neighbor"]
            for name in ["open", "random"]:
                a, b = source.copy(), bought.copy()
                if name == "random":
                    a += rng.integers(lengths[d["match"][a]])
                    b += rng.integers(lengths[d["match"][b]])
                old = fit(d, a)
                W["warm_" + name] = fit(warm, b)
                comp["warm_" + name] = ["heuristic"]
                synthetic = predict(d, b, old)
                W[name + "/old"] = old
                W[name + "/plus_real"] = fit(d, np.r_[a, b])
                W[name + "/plus_synthetic"] = fit(
                    d, np.r_[a, b], np.concatenate([np.eye(100)[labels[a]], synthetic])
                )
                comp[name + "/plus_real"] = [name + "/old", name + "/plus_synthetic"]
                for n in [1, 8, 32, 128]:
                    W[f"{name}/{n}"] = fit(d, b[:n])
                    comp[f"{name}/{n}"] = ["radial", "neighbor"]
            for method, beta in W.items():
                stats[method][te] += (
                    metrics(
                        predict(warm if method.startswith("warm_") else d, te, beta),
                        labels[te],
                    )
                    / 10
                )
        print(len(te), flush=True)
    out = {}
    for which, scope in [("opening", d["turn"] == 0), ("later", d["turn"] >= 1)]:
        use = np.flatnonzero(scope & (d["game"] != 1))
        out[which] = summarize(d, use, stats, comp)
    Path("history.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
