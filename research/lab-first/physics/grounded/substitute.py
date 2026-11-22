"""Substitute a real rating into the formula used to produce PhyWorld DPO pairs."""

import numpy as np
from common import AXES, MODEL_NAMES, aggregate, bands_for, interval
from pairs import arrangements


def study(rows):
    n = len(rows) // 2
    b = bands_for([x["group"] for x in rows[::2]])
    ids, source, target, w = arrangements([x["votes"] for x in rows], False)
    s = source[:, 0].sum(1) - source[:, 1].sum(1)
    y = target[:, 0].sum(1) - target[:, 1].sum(1)
    dpo = {m: np.array([r[m] for r in rows]).reshape(n, 2, 3)[ids] for m in MODEL_NAMES}
    dpo["mean"] = np.mean(list(dpo.values()), axis=0)
    out = {}
    for teacher, values in dpo.items():
        before = values[:, 0].sum(1) - values[:, 1].sum(1)
        cases = {"auto": before[None, :], "human_full": s[None, :]}
        diff = source - values
        for axis, label in enumerate(AXES):
            delta = np.stack([diff[:, 0, axis], -diff[:, 1, axis]])
            cases[label + "_one"] = before[None, :] + delta
            cases[label + "_two"] = before[None, :] + delta.sum(0, keepdims=True)
            cases[label + "_omitted_from_full"] = s[None, :] - delta.sum(
                0, keepdims=True
            )
        stats = {}
        for name, scores in cases.items():
            # No source margin gives a uniformly random selection.
            sign = np.sign(scores)
            agreement = 0.5 + 0.5 * sign * np.sign(y)[None, :]
            advantage = sign * y[None, :] / 6
            include = abs(scores) >= 1
            data = np.stack(
                [
                    agreement.mean(0),
                    advantage.mean(0),
                    include.mean(0),
                    (include * agreement).mean(0),
                ],
                axis=-1,
            )
            stats[name] = aggregate(ids, w, data, n)
        rowscores = {}
        for name, val in stats.items():
            precision, adv, yield_, wins = val.mean(0)
            info = {
                "accuracy": round(precision, 5),
                "added_quality_over_random": round(adv, 5),
                "fraction_passing_margin_filter": round(yield_, 5),
                "accuracy_filtered": round(wins / yield_, 5) if yield_ else None,
            }
            compare = "human_full" if name.endswith("omitted_from_full") else "auto"
            delta = val - stats[compare]
            if compare != name:
                info["change_in_accuracy"] = interval(b, delta[:, 0])
                info["change_in_quality"] = interval(b, delta[:, 1])
            rowscores[name] = info
        out[teacher] = rowscores
    return out
