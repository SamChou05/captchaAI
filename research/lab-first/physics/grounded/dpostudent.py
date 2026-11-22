"""Train to pick a DPO winner with 64 observed ratings on other prompt pairs."""

import itertools

import numpy as np
from common import (
    AXES,
    DRAWS,
    MODEL_NAMES,
    bands_for,
    data_arrays,
    interval,
    predict,
    splits,
)
from pairs import delta


def targets(rows):
    result = []
    for a, b in zip(rows[::2], rows[1::2]):
        vals = []
        for x, y in itertools.product(a["votes"].values(), b["votes"].values()):
            avg = (x.sum() + y.sum()) / 6
            diff = (x.sum() - y.sum()) / 3
            vals.append([avg, diff, np.sign(diff)])
        result.append(np.mean(vals, axis=0))
    return np.array(result).T


def study(rows):
    # The target voters are used only for evaluation.
    avg, diff, winner = targets(rows)
    n = len(avg)
    rich = delta(data_arrays(rows, with_codex=True))
    axes = [*AXES, "full"]
    model_score = {}
    for name in MODEL_NAMES:
        v = delta(np.array([r[name] for r in rows]))
        model_score[name] = np.column_stack([v, v.mean(axis=1)])
    predictions = {}
    for fname, data in model_score.items():
        predictions["fixed_" + fname] = np.sign(data[:, -1])
    predictions["fixed_veo"] = np.ones(n)
    for fi, (mask, people) in enumerate(splits(rows)):
        te = np.flatnonzero(mask[::2])
        options = {
            i: (list(people[2 * i].values()), list(people[2 * i + 1].values()))
            for i in np.flatnonzero(~mask[::2])
            if people[2 * i] and people[2 * i + 1]
        }
        rng = np.random.default_rng(63147 + fi)
        for rep in range(DRAWS):
            tr = rng.choice(list(options), 32, replace=False)
            scores = []
            for i in tr:
                left, right = options[i]
                rating = left[rng.integers(len(left))] - right[rng.integers(len(right))]
                scores.append(np.r_[rating, rating.mean()])
            h = np.stack(scores)
            labels = {
                "human": h,
                "shuffled": rng.permutation(h),
                **{k: v[tr] for k, v in model_score.items()},
            }
            m = np.zeros((n, len(labels) * 4))
            m[tr] = np.column_stack(list(labels.values()))
            z = predict(rich, m, np.ones(n), tr, te)
            for ix, name in enumerate(labels):
                for j, k in enumerate(axes):
                    policy = name + "_" + k
                    if policy not in predictions:
                        predictions[policy] = np.zeros(n)
                    predictions[policy][te] += np.sign(z[:, 4 * ix + j]) / DRAWS
    boot = bands_for([r["group"] for r in rows[::2]])
    out = {}
    for metric, offset, slope in [
        ("agreement", 0.5, winner / 2),
        ("selected_composite", avg, diff / 2),
    ]:
        val = {k: offset + slope * v for k, v in predictions.items()}
        raw = {k: round(float(x.mean()), 5) for k, x in val.items()}
        comp = {}
        for criterion in axes:
            h = val["human_" + criterion]
            comp[criterion] = {}
            for name in ("shuffled", *MODEL_NAMES):
                p = name + "_" + criterion
                comp[criterion][p] = interval(boot, h - val[p])
                if name != "shuffled":
                    p = name + "_full"
                    comp[criterion][p] = interval(boot, h - val[p])
                    comp[criterion]["fixed_" + name] = interval(
                        boot, h - val["fixed_" + name]
                    )
        out[metric] = {"mean": raw, "human_minus": comp}
    return out
