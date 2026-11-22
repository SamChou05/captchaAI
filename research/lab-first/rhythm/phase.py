"""How well does an early tap forecast phase given madmom's tempo trajectory?"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from prepare import read, region
from select_tracks import N, grouped_sum, user_roles
from summarize import bootstrap

PHASE = np.arange(64) / 64
CONDITIONS = [
    ("cold1", 0, 1, 3),
    ("cold2", 0, 2, 3),
    ("cold4", 0, 4, 3),
    ("cold4_5", 0, 4, 5),
    ("warm1", 10, 1, 3),
    ("warm2", 10, 2, 3),
    ("warm4", 10, 4, 3),
    ("first15", 0, None, 15),
]


def position(grid, t):
    slot = np.clip(np.searchsorted(grid, t), 1, len(grid) - 1)
    return (t - grid[slot - 1]) / (grid[slot] - grid[slot - 1])


def vector(p):
    if not len(p):
        return [0, 0]
    z = np.exp(p * 2j * np.pi).mean()
    return [z.real, z.imag]


def data(root):
    source, seqs, panels, (a, b) = read(root)
    selected = sorted(set(a) & set(b))
    keys = sorted(panels)
    loc = {k: i for i, k in enumerate(keys)}
    pools = user_roles({"panels": np.array([panels[s] for s in keys])})
    d = defaultdict(list)
    for i, id in enumerate(selected):
        mm, bt = a[id], b[id]
        v = vector(position(mm, bt))
        meta = [1, np.log(np.median(np.diff(mm))), *v]
        d["country"].append(source[id])
        for pid, t in seqs[id].items():
            d["song"].append(i)
            d["pool"].append(pools[loc[pid]])
            d["features"].append(meta)
            late = position(mm, region(t, 15, 30))
            d["target"].append(vector(late))
            dist = np.abs((late[:, None] - PHASE[None, :] + 0.5) % 1 - 0.5)
            d["hit"].append((dist <= 0.125).sum(0) / max(1, len(late)))
            for k, start, n, span in CONDITIONS:
                prefix = region(t, start, start + span)[:n]
                ok = bool(len(prefix) and (n is None or len(prefix) == n))
                d[k].append(vector(position(mm, prefix)) if ok else [np.nan, np.nan])
    return {k: np.asarray(v) for k, v in d.items()}


def fit(x, y, w, tr, te):
    a = x[tr]
    b = (a * w[tr, None]).T
    coef = np.linalg.solve(b @ a + 0.5 * np.eye(a.shape[1]), b @ y[tr])
    return x[te] @ coef


def run(d):
    song = d["song"]
    pool = d["pool"]
    f = np.zeros(N, dtype=int)
    for k, (_, te) in enumerate(GroupKFold(5).split(f, groups=d["country"])):
        f[te] = k
    result = defaultdict(list)
    for rotation in range(3):
        training = pool == rotation
        select = pool == (rotation + 1) % 3
        score = pool == (rotation + 2) % 3
        total, n = grouped_sum(song[training], d["target"][training])
        w = 1 / n[song, 0]
        target_other = (total[song] - d["target"]) / (n[song] - 1)
        y = np.column_stack([target_other, d["target"]])
        hit, n_eval = grouped_sum(song[score], d["hit"][score])
        truth = [(hit / n_eval)[song], d["hit"]]
        picks = defaultdict(lambda: np.zeros((len(song), 4)))
        for k in range(5):
            tr = training & (f[song] != k)
            te = select & (f[song] == k)
            x = d["features"]
            picks["raw_madmom"][te] = [1, 0, 1, 0]
            base = fit(x, y, w, tr, te)
            picks["auto"][te] = base
            for label, _, _, _ in CONDITIONS:
                early = d[label]
                ok = np.isfinite(early).all(1)
                picks[label][te] = base
                picks[label][te & ok] = fit(
                    np.column_stack([x, early]), y, w, tr & ok, te & ok
                )
                picks[label + "_raw"][te] = base
                picks[label + "_raw"][te & ok] = np.tile(early[te & ok], (1, 2))
        for key, value in picks.items():
            val = value[select].reshape(-1, 2, 2)
            pos = (
                np.arctan2(val[:, :, 1], val[:, :, 0]) / (2 * np.pi) * 64
            ).round().astype(int) % 64
            v = np.column_stack([truth[j][select, pos[:, j]] for j in range(2)])
            total, n = grouped_sum(song[select], v)
            result[key].append(total / n)
    avg = {k: np.mean(v, 0) for k, v in result.items()}
    w = bootstrap(d["country"])
    return {
        k: {
            "score": v.mean(0).tolist(),
            "delta": (v - avg["auto"]).mean(0).tolist(),
            "ci": np.quantile(w @ (v - avg["auto"]), [0.025, 0.975], axis=0).T.tolist(),
        }
        for k, v in avg.items()
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("GlobalTap-main/data"))
    print(json.dumps(run(data(ap.parse_args().data)), indent=2))
