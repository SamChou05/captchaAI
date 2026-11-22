"""How much does a glitch vote add on a new video pair? Run alongside scores.csv.gz."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom


def data(direct):
    with gzip.open("scores.csv.gz", "rt") as f:
        rows = [r for r in csv.DictReader(f) if not direct or r["direct"]]
    prompt = np.array([r["prompt_group"] for r in rows])
    order = np.random.default_rng(9852).permutation(np.unique(prompt))
    fold = np.array([list(order).index(v) % 5 for v in prompt])
    n = np.array([int(r["n"]) for r in rows])
    a = np.array([int(r["wins1"]) for r in rows])
    models = sorted({r["model1"] for r in rows} | {r["model2"] for r in rows})
    identity = np.array(
        [[int(m == r["model1"]) - int(m == r["model2"]) for m in models] for r in rows]
    )
    names = ["vq", "mq", "ta", "qwen"] + (["direct"] if direct else [])
    x = np.array([[float(r[key]) for key in names] for r in rows])
    assert len(rows) == (150 if direct else 1650) and len(order) == 24 and n.min() >= 35
    return {
        "n": n,
        "a": a,
        "y": a / n,
        "fold": fold,
        "prompt": prompt,
        "identity": identity,
        "names": names,
        "x": x,
    }


def fit(d, train, reg=8):
    x = d["x"]
    # RMS scaling preserves signed pair contrasts.
    x = x / (np.sqrt(np.mean(x[train] ** 2, axis=0)) + 1e-8)
    x = np.column_stack([x, d["identity"]])
    a = x[train]
    beta = np.linalg.solve(
        a.T @ a + reg * np.eye(a.shape[1]), a.T @ (d["y"][train] - 0.5)
    )
    return np.clip(0.5 + x @ beta, 0, 1)


def losses(p, panel_mass, pop, prior):
    choose = np.sign(p - 0.5)
    gain = 0.5 + choose * (pop - 0.5)
    majority = 0.5 + choose * np.sign(pop - 0.5) / 2
    brier = p * p + pop * (1 - 2 * p)
    change = abs(choose - np.sign(prior - 0.5)) * 0.5
    return {
        name: (panel_mass * x).sum(1)
        for name, x in [
            ("agreement", gain),
            ("majority", majority),
            ("brier", brier),
            ("change", change),
        ]
    }


def ci(v, group):
    _, idx = np.unique(group, return_inverse=True)
    g = idx.max() + 1
    w = np.random.default_rng(763).multinomial(g, np.ones(g) / g, size=5000)
    boot = (w @ np.bincount(idx, weights=v)) / (w @ np.bincount(idx))
    return [v.mean(), *np.quantile(boot, [0.025, 0.975])]


def compare(d, k):
    n = d["n"][:, None]
    wins = d["a"][:, None]
    j = np.arange(k + 1)[None, :]
    mass = hypergeom.pmf(j, n, wins, k)
    assert np.allclose(mass.sum(1), 1.0)
    rem = np.clip((wins - j) / (n - k), 0, 1)
    assert np.allclose((mass * rem).sum(1), d["y"])
    q = j / k
    prior = np.empty((len(n), 1))
    updated = np.empty_like(rem, dtype=float)
    fold = d["fold"]
    weights = []
    for f in range(5):
        tr = fold != f
        inner = np.zeros(len(tr))
        for h in range(5):
            if f != h:
                m = fold == h
                inner[m] = fit(d, tr & ~m)[m]
        center = inner[tr, None]
        dx = q - center
        w = np.clip(
            (mass[tr] * dx * (rem[tr] - center)).sum() / (mass[tr] * dx**2).sum(), 0, 1
        )
        weights.append(w)
        prior[~tr, 0] = fit(d, tr)[~tr]
        updated[~tr] = (1 - w) * prior[~tr] + w * q
    methods = {"prior": prior, "updated": updated, "panel": q}
    stats = {m: losses(x, mass, rem, prior) for m, x in methods.items()}
    result = {m: {k: float(v.mean()) for k, v in r.items()} for m, r in stats.items()}
    result["interpolation"] = float(np.mean(weights))
    for name in ("majority", "agreement", "brier"):
        result[name + "_difference"] = ci(
            stats["updated"][name] - stats["prior"][name], d["prompt"]
        )
    return result


def transfer(d):
    """Matched labels for learning to select new pairs, with no vote on the test pair."""
    rng = np.random.default_rng(3032)
    # Stronger automatic teacher under each protocol is Qwen: the last feature
    # is pointwise Qwen in the full data, direct paired Qwen in the subset.
    teacher = np.sign(d["x"][:, -1])
    score = {}
    y = d["y"] - 0.5
    for budget in [64, "all"]:
        n = 100 if budget == 64 else 1
        names = ["human", "pseudo", "identity_human"]
        vals = np.zeros((3, len(y)))
        for f in range(5):
            test = d["fold"] == f
            tr = np.flatnonzero(~test)
            z = d["x"] / (np.sqrt((d["x"][tr] ** 2).mean(0)) + 1e-8)
            x = np.column_stack([z, d["identity"]])
            for _ in range(n):
                idx = tr if budget == "all" else rng.choice(tr, budget, replace=False)
                real = (
                    y[idx]
                    if budget == "all"
                    else (rng.random(budget) < d["y"][idx]) - 0.5
                )
                for j, lab in enumerate([real, teacher[idx] * 0.5, real]):
                    v = d["identity"] if j == 2 else x
                    a = v[idx]
                    beta = np.linalg.solve(a.T @ a + 8 * np.eye(a.shape[1]), a.T @ lab)
                    vals[j, test] += (0.5 + np.sign(v[test] @ beta) * y[test]) / n
        score[str(budget)] = {k: float(v.mean()) for k, v in zip(names, vals)}
        score[str(budget)]["delta_vs_pseudo"] = ci(vals[0] - vals[1], d["prompt"])
    return score


def empirical(d):
    y = d["y"]
    automatic = {}
    for i, k in enumerate(d["names"]):
        decide = np.sign(d["x"][:, i])
        automatic[k] = {
            "agreement": float(np.mean(0.5 + decide * (y - 0.5))),
            "majority": float(np.mean(0.5 + decide * np.sign(y - 0.5) / 2)),
        }
    return {
        "pairs": len(y),
        "votes": int(d["n"].sum()),
        "automatic": automatic,
        "transfer": transfer(d),
        "panels": {k: compare(d, k) for k in (1, 3, 5)},
    }


if __name__ == "__main__":
    out = {
        k: empirical(data(d)) for k, d in [("all", False), ("disjoint_direct", True)]
    }
    Path("results.json").write_text(json.dumps(out, indent=2) + "\n")
    for t, r in out.items():
        print(t, r["votes"], r["automatic"])
        for k, v in r["panels"].items():
            print(
                k,
                v["prior"]["agreement"],
                v["updated"]["agreement"],
                v["agreement_difference"],
                v["majority_difference"],
            )
