"""Can small human samples estimate how much a suggestion changes accuracy?"""

import json
from pathlib import Path

import numpy as np
from study import Study, sample


def run():
    d = Study()
    info = d.design(d.gold)
    # Sign effects by whether the advice is correct. Report the accuracy gain
    # from right hints and the accuracy loss from wrong hints on a common scale.
    sign = 2 * info["agrees"] - 1
    rng = np.random.default_rng(90475)
    m = {}
    for r in range(3):
        held = d.target(d.correct, d.partition == r)
        actual = sign * (held[:, 1] - held[:, 0])
        reference = d.target(d.correct, d.partition != r)
        ref = sign * (reference[:, 1] - reference[:, 0])
        for k in range(5):
            test = d.fold == k
            denom = d.weight[~test].sum()
            mass = d.weight[test].sum()

            def avg(v):
                return np.average(v[test], weights=d.weight[test])

            target = avg(actual)
            baseline = dict(
                no_influence=0.0,
                mechanism=avg(sign * info["mechanism"]),
                direct=avg(sign * info["delta"]["blend"]),
                all=np.average(ref[~test], weights=d.weight[~test]),
            )
            for _ in range(100):
                ix, hide, show, p = sample(d, r, k, 128, rng)
                wt = d.weight[ix] / p[ix] / denom
                x = np.mean(wt * sign[ix] * (show - hide))
                cal = 0.5 * x + 0.5 * baseline["mechanism"]
                for key, y in {**baseline, "human": x, "calibration": cal}.items():
                    m.setdefault(key, []).append([mass, y, target])
    out = {}
    for k, rows in m.items():
        w, y, t = np.array(rows).T
        out[k] = dict(
            mean_estimate=np.average(y, weights=w),
            mean_target=np.average(t, weights=w),
            rmse=np.average((y - t) ** 2, weights=w) ** 0.5,
        )
    return out


if __name__ == "__main__":
    Path("magnitude.json").write_text(json.dumps(run(), indent=2) + "\n")
