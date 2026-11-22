"""Stress-test the unknown tap location inside the worker's chosen painted region."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import boot, coordinates, folds, interval, region_key
from select_target import data, recommend


def run(root, src):
    marks, info = data(root)
    config = json.loads(Path("fitted.json").read_text())
    groups = folds(marks)
    samples = dict(np.load(src))
    out = {}
    for label, px, py in [("rclicks", "x", "y"), ("uniform", "uniform_x", "uniform_y")]:
        points = coordinates(np.stack([samples[px], samples[py]], -1))
        results = []
        for uid, (early, cal, visitor, target) in marks.items():
            take = samples["id"] == uid
            assert np.array_equal(samples["worker"][take], visitor["worker"])
            loc = points[take]
            assert np.array_equal(loc[:, 0] >= 0, visitor["point"] >= 0)
            regions = region_key(early)
            ok = (loc >= 0) & (regions[loc] > 0)
            cfg = config[str(groups[uid])]
            vote = target["mask"].mean(0)
            model = info[uid]
            row = {
                "valid": (loc >= 0).mean(),
                "pass": ok.mean(),
                "codex": float(regions[model[2]["codex1"]] > 0) * (loc >= 0).mean(),
            }
            scores = {
                name: 0.0 for name in ("human", "pseudo", "base", "region", "copy")
            }
            if np.any(ok):
                choose = recommend(early, cal, model, cfg, regions, False)
                positions, masses = np.unique(loc[ok], return_counts=True)
                for position, weight in zip(positions, masses, strict=True):
                    decision = choose(position)
                    for arm in scores:
                        scores[arm] += vote[decision[arm]] * weight / loc.size
            results.append({**row, **scores})
        r = {k: np.array([q[k] for q in results]) for k in results[0]}
        w = boot(len(results))
        out[label] = {
            "pass_given_nonempty": interval(r["pass"], r["valid"], w),
            "human_minus_codex_pass": interval(r["pass"] - r["codex"], r["valid"], w),
            "recommend_hit": {k: r[k].sum() / r["pass"].sum() for k in scores},
            "human_minus_base": interval(r["human"] - r["base"], r["pass"], w),
            "human_minus_pseudo": interval(r["human"] - r["pseudo"], r["pass"], w),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2]), indent=2))
