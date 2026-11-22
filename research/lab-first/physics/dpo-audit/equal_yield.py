"""Compare panels and ablations at equal acceptance of the strongest margins."""

import numpy as np

from data import AXES, build, load, save_json
from heldout import interval, options


def collect():
    scores, _, screens = build(load())
    records = []
    for (a, b), ids in screens.items():
        x, y = scores[a], scores[b]
        if min(len(x), len(y)) < 3:
            continue
        for person in ids:
            target = sum(x[person]) - sum(y[person])
            xa = [v for u, v in x.items() if u != person]
            xb = [v for u, v in y.items() if u != person]
            delta, _ = options(xa, xb, 2)
            total = delta.sum(1)
            profiles = {
                "three_axes": total,
                "one_reviewer": options(xa, xb, 1)[0].sum(1),
            }
            for j, axis in enumerate(AXES):
                profiles[axis + "_dropped"] = total - delta[:, j]
            count = {}
            for k, v in profiles.items():
                correct = 0.5 + 0.5 * np.sign(v * target)
                both = np.column_stack(
                    [
                        np.bincount(abs(v), minlength=25),
                        np.bincount(abs(v), weights=correct, minlength=25),
                    ]
                )
                count[k] = both / len(v)
            records.append((a[0], count))
    return records


def main():
    rows = collect()
    keys = list(rows[0][1])
    ids, inv = np.unique([n for n, v in rows], return_inverse=True)
    s = len(ids)
    mat = np.zeros((s, len(keys), 25, 2))
    for j, (_, vals) in enumerate(rows):
        mat[inv[j]] += np.stack(list(vals.values()))
    w = np.random.default_rng(245).multinomial(s, np.ones(s) / s, size=4000)
    w = np.vstack([np.ones(s), w])
    total = (w @ mat.reshape(s, -1)).reshape((len(w), *mat.shape[1:]))
    # Fix yield to the reference three-axis, two-rater threshold in each resample.
    out = {}
    for margin in (1, 2, 3, 4):
        keep = total[:, 0, margin * 2 :, 0].sum(1)
        results = {}
        for j, name in enumerate(keys):
            mass = total[:, j, ::-1, 0]
            hit = total[:, j, ::-1, 1]
            left = keep[:, None] - (mass.cumsum(axis=1) - mass)
            portion = np.clip(left / np.maximum(mass, 1.0e-9), 0.0, 1.0)
            value = (portion * hit).sum(1) / keep
            if j == 0:
                base = value
            results[name] = dict(
                accuracy=interval(value), all_three_advantage=interval(base - value)
            )
        out[margin] = dict(coverage=float(keep[0] / len(rows)), methods=results)
    save_json("equal_yield.json", out)


if __name__ == "__main__":
    main()
