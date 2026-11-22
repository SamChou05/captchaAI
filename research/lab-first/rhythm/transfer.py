"""Train a song-only selector from sparse listener gestures on other songs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from prepare import f1, grids, read, region
from select_tracks import N, centered, grouped_sum, user_roles
from summarize import bootstrap


def prefix(t, b):
    return f1(t, region(b, t[0] - 0.070000001, t[-1] + 0.070000001))


def make(root, d):
    _, seq, panels, (mm, bt) = read(root)
    items = sorted(panels)
    tasks = [(0, 1), (0, 2), (0, 4), (10, 2)]
    score = np.full((len(d["person"]), 4, 10), np.nan)
    auto = []
    for i, s in enumerate(d["stem"]):
        candidates = grids(mm[s], bt[s])
        grid = [region(g, 15, 30) for g in candidates]
        auto.append([[f1(native, g) for g in grid] for native in grid[:2]])
        for j in np.flatnonzero(d["song"] == i):
            taps = seq[s][items[d["person"][j]]]
            for k, (start, n) in enumerate(tasks):
                sub = region(taps, start, start + 3)[:n]
                if len(sub) == n:
                    score[j, k] = [prefix(sub, g) for g in candidates]
    return score, np.array(auto)


def train(d, score, auto):
    folds = np.zeros(N, dtype=int)
    for k, (_, te) in enumerate(GroupKFold(5).split(folds, groups=d["source"])):
        folds[te] = k
    x = centered(d["features"])
    pool = user_roles(d)[d["person"]]
    rng = np.random.default_rng(235046)
    vals = defaultdict(lambda: np.zeros(N))
    for r in range(3):
        data = pool != r
        total, n = grouped_sum(d["song"][~data], d["utility"][~data])
        truth = total / n
        ids = [np.flatnonzero((d["song"] == i) & data) for i in range(N)]
        for k in range(5):
            tr = np.flatnonzero(folds != k)
            te = np.flatnonzero(folds == k)
            scale = x[tr].std((0, 1))
            scale[scale < 1e-8] = 1
            z = x / scale

            def fit(pred, sets, te=te, z=z, truth=truth):
                X = z[sets].reshape(-1, z.shape[-1])
                beta = np.linalg.solve(
                    X.T @ X + 5 * np.eye(X.shape[1]), X.T @ centered(pred).ravel()
                )
                return truth[te, (z[te] @ beta).argmax(1)]

            vals["madmom"][te] += truth[te, 0] / 3
            for _ in range(30):
                songs = rng.choice(tr, 64, replace=False)
                visits = []
                used = set()
                for song in songs:
                    ix = next(
                        i
                        for i in rng.permutation(ids[song])
                        if d["person"][i] not in used
                    )
                    visits.append(ix)
                    used.add(d["person"][ix])
                for j, key in enumerate(
                    ["cold1", "cold2", "cold4", "warm2", "later15"]
                ):
                    u = score[visits, j] if j < 4 else d["utility"][visits]
                    a = np.isfinite(u[:, 0])
                    subset = songs[a]
                    for kind, p in [
                        ("human", u[a]),
                        ("auto", auto[subset].mean(1)),
                        ("madmom", auto[subset, 0]),
                    ]:
                        vals[f"{key}_{kind}"][te] += fit(p, subset) / 90
    out = {}
    w = bootstrap(d["source"])
    for k, v in vals.items():
        if k.endswith("_human"):
            delta = v - vals[k.replace("_human", "_auto")]
            raw = v - vals["madmom"]
            out[k] = {
                "score": v.mean(),
                "pseudo": vals[k.replace("_human", "_auto")].mean(),
                "madmom_pseudo": vals[k.replace("_human", "_madmom")].mean(),
                "gain_vs_pseudo": [
                    delta.mean(),
                    *np.quantile(w @ delta, [0.025, 0.975]),
                ],
                "gain_vs_madmom": [raw.mean(), *np.quantile(w @ raw, [0.025, 0.975])],
            }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("GlobalTap-main/data"))
    ap.add_argument("--cache", type=Path, default=Path("data.npz"))
    args = ap.parse_args()
    d = dict(np.load(args.cache))
    print(json.dumps(train(d, *make(args.raw, d)), indent=2))
