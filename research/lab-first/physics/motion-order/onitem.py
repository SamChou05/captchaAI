"""Measure whether a direct preference helps choose against other rivals or on another seed."""

import numpy as np

from features import design, folds, ridge
from metrics import interval, sign, weights
from transfer import CANDIDATES, conflict


def payoff(pred, ref):
    return ref.mean(axis=-1) + 0.5 * sign(pred) * (ref[:, :, 0] - ref[:, :, 1])


def outcome(groups, x, labels, ref):
    target = ref[:, :, 0] - ref[:, :, 1]
    series = {k: v.copy() for k, v in x.items() if k in CANDIDATES}
    series["observed"] = labels
    series["random"] = np.zeros_like(target)
    for k in ("full", "without_id", "selector", "identity", "codex"):
        if k == "full":
            base = design(x, True)
        elif k == "without_id":
            base = design(x, False)
        elif k == "identity":
            base = design(x, mode="identity")
        elif k == "codex":
            base = x["codex"][:, :, None]
        for tr, te in folds(groups):
            if k == "selector":
                best = max(
                    CANDIDATES, key=lambda name: (sign(x[name][tr]) * target[tr]).mean()
                )
                base = x[best][:, :, None]
            for name, p in [
                ("prior", base),
                ("human", np.concatenate([base, labels[:, :, None]], -1)),
                ("teacher", np.concatenate([base, x["codex"][:, :, None]], -1)),
            ]:
                tag = k + "_" + name
                scores = ridge(
                    p[tr].reshape(-1, p.shape[-1]),
                    target[tr].ravel(),
                    p[te].reshape(-1, p.shape[-1]),
                )
                if tag not in series:
                    series[tag] = np.empty_like(labels)
                series[tag][te] = scores.reshape(len(te), 6)
    metric = {k: payoff(v, ref) for k, v in series.items()}
    comp = []
    for method in ["full", "without_id", "selector", "identity", "codex"]:
        a = method + "_human"
        comp.extend(
            (a, m)
            for m in [
                method + "_prior",
                method + "_teacher",
                "full_prior",
                "identity_prior",
                "codex",
            ]
        )
    comp.extend([("observed", "codex"), ("observed", "full_prior")])
    w = weights(groups)
    d = {}
    for cohort, mask in [
        ("all", np.ones_like(labels, bool)),
        ("conflict", conflict(x)),
    ]:
        d[cohort] = {
            "n": int(mask.sum()),
            "means": {k: round(float(v[mask].mean()), 5) for k, v in metric.items()},
            "effects": {
                a + "−" + b: interval(w, metric[a] - metric[b], mask) for a, b in comp
            },
        }
    return d


def study(groups, labels, x, targets):
    ref = (targets["other_seeds"] + 1) / 2
    item = np.stack([ref, 1 - ref], axis=-1)
    return {
        "other_seeds": outcome(groups, x, labels, item),
        "other_rivals": outcome(groups, x, labels, targets["other_rivals"]),
    }
