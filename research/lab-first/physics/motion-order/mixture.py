"""Low-dimensional calibration for deciding which model comparisons have a meaningful winner."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from features import DRAWS, folds, load
from tie import asdist, stats, summary, teacher


def estimates(groups, x, y):
    raw = teacher(x)
    raw.pop("mean")
    shape = raw["match"].shape
    raw["tie"] = np.tile([0.0, 0, 1], (*shape[:2], 1))
    raw["uniform"] = np.full(shape, 1.0 / 3)
    raw["fixed_pair"] = (raw["qevent"] + raw["match"]) / 2
    raw["fixed_three"] = (raw["qevent"] + raw["match"] + raw["codex"]) / 3
    matrix = np.stack([v for k, v in raw.items() if not k.startswith("fixed")], axis=-1)
    m = matrix.shape[-1]
    sources = {
        "human": asdist(y),
        "shuffled": asdist(y),
        **{
            k: v for k, v in raw.items() if k in ("qevent", "fixed_pair", "fixed_three")
        },
    }
    rng = np.random.default_rng(31592)
    result = {}
    learned = []
    for tr, te in folds(groups):
        for _ in range(DRAWS):
            ids = rng.choice(tr, 64, replace=False)
            edge = rng.integers(0, 6, 64)
            out = {k: v[te] for k, v in raw.items()}
            X = matrix[ids, edge].reshape(-1, m)
            test = matrix[te]
            lhs = np.vstack([X, np.full(m, 100.0), np.eye(m)])
            for key, p in sources.items():
                z = p[ids, edge]
                if key == "shuffled":
                    z = z.copy()
                    for i in range(6):
                        flag = edge == i
                        z[flag] = rng.permutation(z[flag])
                rhs = np.r_[z.ravel(), 100.0, np.ones(m) / m]
                coef = nnls(lhs, rhs)[0]
                coef /= coef.sum()
                if key == "human":
                    learned.append(coef)
                out["student_" + key] = test @ coef
            for k, p in out.items():
                if k not in result:
                    result[k] = np.zeros((len(y), 6))
                result[k][te] += stats(p, y[te]) / DRAWS
    columns = list(raw.keys())[:m]
    return result, dict(zip(columns, np.mean(learned, axis=0)))


def analyze(groups, x, y):
    acc, coef = estimates(groups, x, y)
    r = summary(groups, acc)
    r["weights"] = coef
    return r


if __name__ == "__main__":
    groups, y, x, *_ = load()
    Path("mixture.json").write_text(json.dumps(analyze(groups, x, y), indent=2) + "\n")
