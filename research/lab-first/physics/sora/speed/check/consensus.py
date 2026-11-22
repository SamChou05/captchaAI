"""Replay speed prescreens exactly conditional on each archived vote histogram."""

import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pace

SCREENS = {4: (3, 4), 5: (3, 4, 5), 10: (6, 7, 8, 9, 10)}
PRIMARY = {(4, 4), (5, 4), (10, 8)}
EYE = np.eye(3)


def screens(counts, k):
    n = counts.sum(1)
    h = np.array([(a, b, k - a - b) for a in range(k + 1) for b in range(k - a + 1)])
    choose = np.array(
        [[comb(i, j) for j in range(k + 1)] for i in range(n.max() + 1)], float
    )
    den = choose[n, k]
    weights = choose[counts[:, None, :], h].prod(2) / np.maximum(1, den[:, None])
    assert np.allclose(weights.sum(1), n >= k)
    remaining = counts[:, None, :] - h
    return h, weights, remaining


def automated(data):
    calls = {k: p[0] for k, p in pace.raw(data).items()}
    for method in ["visual", "all", "short", "specialist", "extended"]:
        features = pace.matrix(data, method)
        if features.shape[1]:
            calls[method] = pace.crossfit(data, features)[0]
    calls["prior"] = pace.crossfit(data, np.zeros((len(data["ids"]), 1)))[0]
    return calls


def decision(scores):
    tied = scores == scores.max(-1, keepdims=True)
    return tied / tied.sum(-1, keepdims=True)


def eligible_fit(data, mask, x, targets):
    # Learn the chance of a qualifying key of each category without this clip's votes.
    ds = {k: data[k][mask] for k in ["counts", "folds", "ids"]}
    return pace.crossfit(ds, x[mask], targets=targets[mask])[0]


def sums(joint):
    return joint.sum(-1), np.diagonal(joint, axis1=-2, axis2=-1)


def summary(joint):
    total, correct = sums(joint.sum(0))
    received = joint.sum((0, 1))
    score = np.divide(correct, total, out=np.full(3, np.nan), where=total > 0)
    return {
        "match": float(correct.sum() / total.sum()),
        "by_key": [None if np.isnan(x) else float(x) for x in score],
        "balanced": float(score.mean()) if np.all(total > 0) else None,
        "matched_marginal_chance": float(total @ received / total.sum() ** 2),
        "response_marginal": (received / total.sum()).tolist(),
    }


def interval(x):
    values = x[np.isfinite(x)]
    if len(values) == 0:
        return None
    return np.percentile(values, [2.5, 97.5]).tolist()


def ratio(num, den):
    return np.divide(
        num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0
    )


def accuracy_ci(human, unit, boot):
    mass, hits = sums(human)
    _, model = sums(unit)
    denominator = boot @ mass
    difference = boot @ (hits - model)
    return {
        "gap": float((hits - model).sum() / mass.sum()),
        "gap_ci": interval(ratio(difference.sum(-1), denominator.sum(-1))),
        "macro_gap_ci": interval(ratio(difference, denominator).mean(-1)),
    }


def stats(data, counts, mask, h, w, remaining, calls, boot, detail):
    n = counts.sum(1)
    key = EYE[h.argmax(1)]
    p = remaining / np.maximum(1, n - h[0].sum())[:, None, None]
    mass = (w @ key) * mask[:, None]
    human = np.einsum("ih,hk,ihc->ikc", w * mask[:, None], key, p)
    assert np.allclose(human.sum(2), mass)
    denom = mass.sum()
    if denom == 0:
        return {"eligible": int(mask.sum()), "expected_accepted": 0}
    probabilities = mass.sum(1)
    output = {
        "eligible": int(mask.sum()),
        "expected_accepted": float(denom),
        "eligible_coverage": float(denom / mask.sum()),
        "pool_coverage": float(denom / len(mask)),
        "expected_by_key": mass.sum(0).tolist(),
        "effective_clips": float(denom**2 / (probabilities @ probabilities)),
        "human": summary(human),
        "including_key_votes": float((mass * counts / n[:, None]).sum() / denom),
    }
    estimates = {k: decision(p) for k, p in calls.items()}
    estimates["visual_balanced"] = decision(calls["visual"] / calls["prior"])
    if detail:
        raw = eligible_fit(data, mask, pace.matrix(data, "visual"), mass)
        outputs = np.zeros_like(mass)
        outputs[mask] = decision(raw)
        estimates["key_trained"] = outputs
        folds = data["folds"]
        prior = np.zeros_like(mass)
        for f in np.unique(folds):
            prior[folds == f] = decision(mass[folds != f].sum(0))
        estimates["constant_by_fold"] = prior
    metrics = {}
    for name, pred in estimates.items():
        unit = mass[:, :, None] * pred[:, None, :]
        metrics[name] = summary(unit)
        if detail:
            metrics[name].update(accuracy_ci(human, unit, boot))
    expected_humans = np.trace(human, axis1=1, axis2=2)
    output["human"]["ci"] = interval(
        ratio(boot @ expected_humans, boot @ probabilities)
    )
    output["eligible_coverage_ci"] = interval(
        ratio(boot @ probabilities, boot @ mask.astype(float))
    )
    # The matched public model sees pixels only and never sees the screening panel.
    wrong = 1 - estimates["visual"]
    misses = human * wrong[:, :, None]
    expected = misses.sum((1, 2))
    correct = np.trace(misses, axis1=1, axis2=2)
    output["on_visual_miss"] = {
        "expected_accepted": float(expected.sum()),
        "expected_human_pass": float(correct.sum()),
        "match": float(correct.sum() / expected.sum()) if expected.sum() else None,
        "ci": interval(ratio(boot @ correct, boot @ expected)),
    }
    output["models"] = (
        metrics if detail else {k: v["match"] for k, v in metrics.items()}
    )
    return output


def overall(counts):
    n = counts.sum(1)
    pair = (
        counts[:, :, None] * (counts[:, None, :] - EYE) / (n * (n - 1))[:, None, None]
    )
    mean = summary(pair)
    match = mean["match"]
    chance = mean["matched_marginal_chance"]
    return {
        "items": len(n),
        "votes": int(n.sum()),
        "raw_class_totals": counts.sum(0).tolist(),
        "match": match,
        "chance": chance,
        "kappa": (match - chance) / (1 - chance),
        "mean_modal_share": float((counts.max(1) / n).mean()),
    }
