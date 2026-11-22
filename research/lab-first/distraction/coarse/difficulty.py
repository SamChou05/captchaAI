"""How far must a key extend to admit 90–95% of nonblank point proxies?"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PIXELS, D, admissible, boot, interval, panels
from report import report


def setup(file):
    data = panels(file)
    preds = np.load("automatic.npz")
    rows = []
    for uid, pts in zip(preds["ids"], preds["points"], strict=True):
        early, cal, visitor, _ = data[uid]
        key = admissible(early, 2)
        distances = (
            ndimage.distance_transform_edt(~key[:PIXELS].reshape(D, D)).flatten()
            if key[:PIXELS].any()
            else np.full(PIXELS, np.inf)
        )
        # Do not give credit at a spatial key for a blank submission.
        distances = np.r_[distances, np.inf]
        guesses = dict(zip(preds["names"], pts, strict=True))
        rows.append((uid, distances, cal["point"], visitor["point"], guesses))
    return rows


def by_radius(rows):
    radii = np.arange(137)
    tr = []
    for uid, dist, cal, v, models in rows:
        tr.append((dist[cal, None] <= radii).mean(0))
    train = np.mean(tr, 0) / np.mean(
        [(cal >= 0).mean() for uid, dist, cal, v, ms in rows]
    )
    out = {}
    weight = boot(len(rows))
    for goal in [0.9, 0.95]:
        idx = np.flatnonzero(train >= goal)
        if not len(idx):
            out[str(goal)] = {"best_possible": train[-1]}
            continue
        radius = int(idx[0])
        results = []
        for uid, dist, cal, v, models in rows:
            ok = (v >= 0).mean()
            results.append(
                [
                    (dist[v] <= radius).mean(),
                    ok,
                    (dist[:PIXELS] <= radius).mean() * ok,
                    (dist[models["codex1"]] <= radius) * ok,
                    (dist[models["learned"]] <= radius) * ok,
                ]
            )
        a = np.array(results).T
        scores = {
            s: interval(a[j], a[1], weight)
            for j, s in enumerate(["human", "nonempty", "random", "codex", "learned"])
            if j != 1
        }
        scores["human_minus_codex"] = interval(a[0] - a[3], a[1], weight)
        out[str(goal)] = {
            "radius": radius,
            "calibration": train[radius],
            "test": scores,
        }
    return out


def challenge(rows):
    outcome = dict(np.load("outcomes.npz"))
    ids = np.array([r[0] for r in rows])
    index = {k: i for i, k in enumerate(ids)}
    outcome["ids"] = ids
    outcome["photo"] = np.array([index[k] for k in outcome["id"]])
    out = {}
    for method in ("two_failed", "codex_failed"):
        vals = []
        chosen = []
        for uid, dist, cal, v, ms in rows:
            q = cal[cal >= 0]
            if not len(q) or (dist[q] == 0).mean() < 0.8:
                continue
            if method == "two_failed" and (
                dist[ms["learned"]] == 0 or dist[ms["qwen1"]] == 0
            ):
                continue
            if method == "codex_failed" and dist[ms["codex1"]] == 0:
                continue
            chance = (v >= 0).mean()
            vals.append(
                [
                    (dist[v] == 0).mean(),
                    chance,
                    *(
                        float(dist[ms[k]] == 0) * chance
                        for k in ("codex1", "learned", "qwen1", "external1")
                    ),
                ]
            )
            chosen.append(uid)
        if not chosen:
            continue
        v = np.array(vals).T
        b = boot(len(chosen))
        hit = {
            k: interval(v[j], v[1], b)
            for j, k in enumerate(
                ["visitor", "nonempty", "codex", "learned", "qwen", "specialist"]
            )
            if j != 1
        }
        use = np.isin(outcome["id"], chosen) & outcome["rich"]
        out[method] = {
            "n": len(chosen),
            "ids": chosen,
            "pass": hit,
            "utility": report(outcome, use),
        }
    return out


if __name__ == "__main__":
    rows = setup(sys.argv[1])
    print(json.dumps({"radius": by_radius(rows), "subsets": challenge(rows)}, indent=2))
