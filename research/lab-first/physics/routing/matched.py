"""Match hybrid retention by relaxing the machine margin on each generator family."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route


def analysis(pairs):
    # Same inputs, populations and allocations as the primary report.
    data = route.collect(pairs, "four")
    names = ["one_disagreement", "two_close_half", "two_ratings"]
    groups, ix = np.unique([r["group"] for r in data], return_inverse=True)
    draws = np.random.default_rng(50242).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), 5000
    )[:, ix]
    w = np.vstack([np.ones(len(data)), draws])
    families = np.array([r["family"] for r in data])
    gap = np.abs([r["margin"] for r in data])
    acc = np.array([r["stats"]["auto"][0] for r in data])
    table = {}
    for name in names:
        # Columns 3 and 4 are expected yield and correct retained weight.
        values = np.array([r["stats"][name][3:5] for r in data])
        hyb = w @ values
        auto = np.zeros(len(w))
        for family in sorted(set(families)):
            idx = np.flatnonzero(families == family)
            order = idx[np.argsort(-gap[idx])]
            ends = np.flatnonzero(np.r_[np.diff(gap[order]) != 0, True])
            count = w[:, idx] @ values[idx, 0]
            cumul = np.cumsum(w[:, order], axis=1)[:, ends]
            wins = np.cumsum(w[:, order] * acc[order], axis=1)[:, ends]
            for j in range(len(count)):
                auto[j] += np.interp(count[j], np.r_[0, cumul[j]], np.r_[0, wins[j]])
        human = hyb[:, 1] / hyb[:, 0]
        baseline = auto / hyb[:, 0]
        delta = human - baseline
        table[name] = {
            "retained": hyb[0, 0] / len(data),
            "hybrid_agreement": human[0],
            "auto_agreement": baseline[0],
            "delta": [delta[0], *np.percentile(delta[1:], [2.5, 97.5])],
        }
    return table


if __name__ == "__main__":
    print(json.dumps(analysis(route.prepare(route.cohorts.load())), indent=2))
