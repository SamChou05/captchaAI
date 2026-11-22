"""Exact finite-population RMSE for an audit taking equal numbers per item and message."""

import json
from pathlib import Path

import numpy as np
from study import Study


def run():
    d = Study()
    sign = 2 * d.design(d.gold)["agrees"] - 1
    m = {}
    for r in range(3):
        test = r == d.partition
        train = ~test
        v = d.target(d.correct, train)
        u = d.target(d.correct, test)
        count = d.valid[:, :, d.form[train]].sum(2)
        assert count.min() >= 32
        src = sign * (v[:, 1] - v[:, 0])
        dst = sign * (u[:, 1] - u[:, 0])
        for fold in range(5):
            hold = d.fold == fold
            weight = d.weight[~hold] / d.weight[~hold].sum()
            mu = weight @ src[~hold]
            target = np.average(dst[hold], weights=d.weight[hold])
            for n in [1, 2, 4, 8, 16, 32]:
                var = v * (1 - v) * (count - n) / (n * (count - 1))
                sampling = (weight**2) @ var[~hold].sum(1)
                cost = n * 2 * (~hold).sum()
                mse = (target - mu) ** 2 + sampling
                m.setdefault(n, []).append([d.weight[hold].sum(), cost, mse])
    out = {}
    for n, rows in m.items():
        w, c, e = np.array(rows).T
        out[str(n)] = dict(
            mean_cost=np.mean(c),
            cost_range=[c.min(), c.max()],
            rmse=np.average(e, weights=w) ** 0.5,
        )
    return out


if __name__ == "__main__":
    Path("curve.json").write_text(json.dumps(run(), indent=2) + "\n")
