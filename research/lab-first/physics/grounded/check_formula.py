"""Test the contribution of a timing judgment under the published pair score formula."""

from collections import defaultdict

import numpy as np
from common import MODEL_NAMES, aggregate, bands_for, interval, splits
from pairs import arrangements


def pick(base, change, taps):
    # A source rating replaces a model's rating on the chosen side(s).
    pair_sum = base.sum(axis=2)
    d = pair_sum[:, 0] - pair_sum[:, 1]
    extra = change - base[:, :, 0]
    if taps == 2:
        return np.sign(d + extra[:, 0] - extra[:, 1])
    return 0.5 * (np.sign(d + extra[:, 0]) + np.sign(d - extra[:, 1]))


def study(rows):
    n = len(rows) // 2
    gen = {k: np.stack([r[k] for r in rows]).reshape(n, 2, 3) for k in MODEL_NAMES}
    gen["mean"] = np.mean(list(gen.values()), axis=0)
    fixed = {k: np.sign(y[:, 0].sum(1) - y[:, 1].sum(1)) for k, y in gen.items()}
    p = np.array([r["quality"] for r in rows])
    fixed["probe"] = np.sign(p[::2] - p[1::2])
    fixed["always_veo"] = np.ones(n)
    fixed["always_wan"] = -np.ones(n)
    out = {}
    score = gen["mean"]
    low = abs(score[:, 0].sum(1) - score[:, 1].sum(1)) < 1
    for count in (1, 2):
        store = {}
        prior_choices = []
        for test, vs in splits(rows):
            index, source, target, w = arrangements(vs, False)
            delta = target[:, 0].mean(1) - target[:, 1].mean(1)
            mask = test[::2][index]
            tr = ~mask
            ids = index[mask]
            best = max(
                fixed,
                key=lambda k: np.average(
                    fixed[k][index[tr]] * np.sign(delta[tr]), weights=w[tr]
                ),
            )
            prior_choices.append(best)
            base = gen["mean"][ids]
            rules = {
                "baseline": fixed["mean"][ids],
                "codex_all": fixed["codex"][ids],
                "best_historical": fixed[best][ids],
                "truth": pick(base, source[mask, :, 0], count),
                "drop_dimension": pick(base, np.full((len(ids), 2), 3.0), count),
            }
            for k in MODEL_NAMES:
                rules[k] = pick(base, gen[k][ids, :, 0], count)
            frequency = defaultdict(float)
            for vals, weight in zip(source[tr, :, 0], w[tr]):
                frequency[tuple(vals)] += weight
            denom = sum(frequency.values())
            rules["other_prompt"] = sum(
                weight / denom * pick(base, np.array(vals)[None, :], count)
                for vals, weight in frequency.items()
            )
            for k, choice in rules.items():
                if k not in store:
                    store[k] = np.zeros((n, 2))
                values = np.c_[
                    0.5 + 0.5 * choice * np.sign(delta[mask]), choice * delta[mask] / 2
                ]
                store[k] += aggregate(ids, w[mask], values, n)
        arms = {"prior_choices": prior_choices}
        for subset, mask in [
            ("all", np.ones(n, bool)),
            ("low_margin", low),
            ("high_margin", ~low),
        ]:
            band = bands_for(np.array([r["group"] for r in rows[::2]])[mask])
            estimates = {"n": int(mask.sum())}
            for i, name in enumerate(["accuracy", "quality_over_random"]):
                estimates[name] = {
                    "mean": {
                        m: round(float(v[mask, i].mean()), 5) for m, v in store.items()
                    },
                    "actual_minus": {
                        m: interval(band, (store["truth"] - v)[mask, i])
                        for m, v in store.items()
                        if m != "truth"
                    },
                }
            arms[subset] = estimates
        out[count] = arms
    return out
