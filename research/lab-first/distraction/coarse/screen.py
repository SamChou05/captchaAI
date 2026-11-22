"""Grade distraction-point proxies using withheld early marks on the same pictures."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    PIXELS,
    D,
    admissible,
    boot,
    interval,
    late_points,
    panels,
    point_hits,
)


def metrics(batch, k, radius, options):
    early, cal, visitor, _ = batch
    key = admissible(early, k, radius)
    point = visitor["point"]
    mask = visitor["mask"]
    nonempty = point >= 0
    possible = key[:PIXELS]
    hit = point_hits(key, point)
    q = point_hits(key, cal["point"])
    overlap = (mask & possible).sum(1)
    any_hit = overlap > 0
    pre = (cal["point"] >= 0).sum()
    shown = {
        "nonempty": nonempty.mean(),
        "pass": hit.mean(),
        "possible": possible.any(),
        "pass_with_keep": key[point].mean(),
        "constant_keep": float(key[-1]),
        "best_within_mark": any_hit.mean(),
        "uniform_in_mark": (overlap / np.maximum(mask.sum(1), 1)).mean(),
        "random": possible.mean(),
        "center": float(key[(D // 2) * D + D // 2]),
        "high_cal": q.mean() >= 0.8,
        "high_nonempty": q.sum() / max(1, pre) >= 0.8,
        "responses": len(point),
        "raw_hits": int(hit.sum()),
        "raw_nonempty": int(nonempty.sum()),
    }
    for name, loc in options.items():
        shown[name] = float(loc >= 0 and key[loc])
    return shown


def report(rows, controls):
    table = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    draws = boot(len(rows))
    q = table["nonempty"]
    out = {}
    for cond in ("all", "high_cal", "high_nonempty"):
        w = table[cond] if cond != "all" else np.ones(len(q))
        if not w.any():
            continue
        val = {k: int(w @ table[k]) for k in ("responses", "raw_nonempty", "raw_hits")}
        val["photos"] = int(w.sum())
        for k in ("pass", "pass_with_keep", "constant_keep", "possible", "nonempty"):
            val[k] = interval(w * table[k], w, draws)
        for k in ("pass", "best_within_mark", "uniform_in_mark"):
            val[k + "_nonempty"] = interval(w * table[k], w * q, draws)
        models = {}
        for name in ["random", "center", *controls]:
            m = table[name]
            models[name] = {
                "all": interval(w * m, w, draws),
                "nonempty": interval(w * q * m, w * q, draws),
                "human_minus_model_nonempty": interval(
                    w * (table["pass"] - q * m), w * q, draws
                ),
            }
        val["models"] = models
        out[cond] = val
    return out


def run(path, model):
    data = panels(path)
    ids = list(data)
    guesses = {i: {} for i in ids}
    if model:
        with np.load(model) as d:
            for i, vs in zip(d["ids"], d["points"], strict=True):
                guesses[i] = dict(zip(d["names"], vs, strict=True))
    if model:
        late = late_points(Path(path).parent / "automatic_late.npz")
        for uid, points in guesses.items():
            points["late_blind"] = late[uid]
    result = {}
    for k, radius in ((2, 0), (1, 0), (3, 0), (2, 3), (2, 6)):
        rows = [metrics(data[i], k, radius, guesses[i]) for i in ids]
        result[f"{k}/{radius}"] = report(rows, list(guesses[ids[0]]))
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None), indent=2
        )
    )
