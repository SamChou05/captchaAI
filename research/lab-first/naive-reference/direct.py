"""Ablate the ridge ensemble: update the fresh target-aware model itself."""

import json
from pathlib import Path

import numpy as np

import evaluate
from stronger import ranks


class Raw:
    def __init__(self, rows):
        self.p = np.array([r["aware"] for r in rows])
        self.target = np.array([r["target"] for r in rows])
        self.norm = np.array([r["norm"] for r in rows])

    def predict(self, y, n):
        weights = {i: np.zeros(len(n)) for i in [1, 3]}
        for t in range(12):
            mask = self.target == t
            train = ~np.isin(self.norm, self.norm[mask]) & (n >= 4)
            size = n[train]
            v = y[train] * (1 - y[train])
            loss = (y[train] - self.p[train]) ** 2
            for k, w in weights.items():
                w[mask] = np.clip(
                    (loss - v / (size - 1)).sum()
                    / (loss + v * (size - k) / (k * (size - 1))).sum(),
                    0,
                    1,
                )
        return self.p, weights


def main():
    for pool in ["calibration", "tan"]:
        data = evaluate.load(pool)
        ranks(data, pool)
        scores, _ = evaluate.calculate(data, pool, model_fn=Raw)
        Path("results/direct_" + pool + ".json").write_text(
            json.dumps(scores, indent=2) + "\n"
        )
        print(pool, evaluate.compact(scores))


if __name__ == "__main__":
    main()
