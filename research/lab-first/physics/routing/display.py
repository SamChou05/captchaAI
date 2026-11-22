"""Sensitivity to evidence the two candidates were originally displayed together."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route


def select(ps, eligible):
    for p in ps:
        a, b = p["votes"]
        if not set(a) & set(b):
            continue
        if eligible:
            mean = np.array([np.mean(list(v.values()), axis=0) for v in [a, b]])
            if abs(route.margin(mean)) < 1 - 1e-10:
                continue
        yield p


def evaluate():
    root = Path(__file__).resolve().parents[1]
    history = json.loads((root / "replication/baselines.json").read_text())
    pairs = route.prepare(route.cohorts.load(), baselines=history)
    out = {}
    for eligible in [False, True]:
        alts = list(select(pairs, eligible))
        out["also_margin" if eligible else "shared_worker"] = route.report(
            route.collect(alts, "four")
        )
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
