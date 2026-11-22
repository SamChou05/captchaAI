"""Replicate the exact timing-score substitution while retaining independent worker roles."""

from dataclasses import dataclass

import numpy as np
from common import aggregate
from design import columns, delta, diff, families, sample, tags
from models import learn


def values(aug, target):
    """One column per possible query position. Average uniformly over those positions."""
    margin = target[:, 0] - target[:, 1]
    M = np.asarray(aug)
    if M.ndim == 1:
        M = M[:, None]
    M = np.where(abs(M) < 1e-10, 0, M)
    y = margin[:, None]
    sign = np.sign(M)
    valid = abs(M) >= 1.0 - 1e-10
    label = abs(y) >= 1.0 - 1e-10
    correct = sign * np.sign(y) > 0
    agreement = 0.5 + 0.5 * sign * np.sign(np.where(abs(y) < 1e-10, 0, y))
    # Reference scores are sums in 3..15, convert selected quality to 1..5.
    chosen = (target.sum(1)[:, None] + sign * y) / 6
    return np.column_stack(
        [
            agreement.mean(1),
            chosen.mean(1),
            valid.mean(1),
            (valid * agreement).mean(1),
            (valid * label * correct).mean(1),
            (valid * label * (~correct)).mean(1),
            (valid * (~label)).mean(1),
        ]
    )


def signals(columns, idx, source):
    def change_mass(model):
        q = columns[model]
        return delta(q[:, :, 1:].sum(2))[idx]

    x = source[:, :, 0]
    other = change_mass("mean")
    signs = np.array([1.0, -1.0])
    expected = columns["mean"][idx]
    prior = diff(expected)
    yield "one", prior[:, None] + signs * (x - expected[:, :, 0])
    yield "two", other + delta(x)
    yield "two_binary", other + delta(np.where(x <= 3, 2.0, 4.5))
    yield "two_tertiary", other + delta(np.where(x < 3, 1.5, np.where(x > 3, 4.5, 3.0)))
    yield "two_external", change_mass("external") + delta(x)
    yield "two_fresh", change_mass("answers") + delta(x)
    yield "full_human", diff(source)
    yield "timing_only", delta(x)
    for j, key in [(1, "persistence"), (2, "SA")]:
        yield "two_" + key, prior - delta(expected[:, :, j]) + delta(source[:, :, j])


@dataclass
class Experiment:
    rows: list
    obs: object
    auto: dict
    after: dict
    stats: dict
    by_case: dict
    diagnostics: list
    masks: dict

    @property
    def n(self):
        return len(self.rows) // 2


def run(rows, old, role="strict"):
    n = len(rows) // 2
    obs = sample(rows, role=role)
    base, extra, diag, market = learn(rows, old, obs)
    cols = columns(rows)
    idx = obs.ids
    case = families(rows)
    original = tags(old)
    rate = {name: values(x[idx], obs.target) for name, x in base.items()}
    for name, x in list(signals(cols, idx, obs.source)) + list(extra.items()):
        rate[name] = values(x, obs.target)
    old_choice = np.zeros_like(rate["two"])
    other = delta(cols["mean"][:, :, 1:].sum(2))[idx]
    for te, freq in market:
        for model, histogram in freq.items():
            take = te[idx] & (case[idx] == model)
            for (left, right), weight in histogram.items():
                old_choice[take] += weight * values(
                    other[take] + left - right, obs.target[take]
                )
    rate["shuffle"] = old_choice
    condensed = {k: aggregate(idx, obs.weight, v, n) for k, v in rate.items()}
    selected = np.bincount(idx, minlength=n) > 0
    disagreement = (base["time_phyjudge"] * base["time_answers"]) < 0
    low = abs(base["mean"]) < 1
    masks = {
        "all": selected,
        "low": selected & low,
        "high": selected & ~low,
        "disagree": selected & disagreement,
        "other": selected & ~disagreement,
        "new_prompt": selected & ~np.isin(tags(rows), original),
    }
    for name in np.unique(case):
        masks[name] = selected & (case == name)
    return Experiment(rows, obs, base, extra, rate, condensed, diag, masks)
