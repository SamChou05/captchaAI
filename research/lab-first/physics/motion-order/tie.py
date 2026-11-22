"""Estimate whether a few true preferences teach an evaluator which pairs to keep."""

import json
from pathlib import Path

import numpy as np

from features import DRAWS, PAIRS, design, folds, load, ridge, scores
from metrics import weights


def asdist(y):
    return np.stack((y > 0, y < 0, y == 0), axis=-1).astype(float)


def fromindependent(p):
    vals = []
    for a, b in PAIRS:
        x = p[:, a] * (1 - p[:, b])
        y = p[:, b] * (1 - p[:, a])
        vals.append(np.column_stack([x, y, 1 - x - y]))
    return np.stack(vals, axis=1)


def teacher(x):
    d = np.array(scores("qwen_pairs"))
    p = (d[:, :, 0] + d[:, :, 1, :][:, :, [1, 0, 2]]) / 2
    one = np.array([[v["actions"][0] for v in row] for row in scores("qwen_point")])
    hm = np.array([[v["match"][0] for v in row] for row in scores("qwen_point")])
    base = {
        "codex": asdist(x["codex"]),
        "qpair": p,
        "qevent": fromindependent(one),
        "match": fromindependent(hm),
    }
    base["mean"] = np.mean([base[k] for k in ("codex", "qpair", "qevent")], axis=0)
    return base


def probability(delta, certainty):
    p = np.clip(certainty, 0, 1)
    m = np.clip(delta, -p, p)
    return np.stack([0.5 * (p + m), 0.5 * (p - m), 1 - p], -1)


def threshold(x, q, point):
    # Keep the original margin magnitude when ranking for the fixed-coverage task.
    return asdist(np.where(abs(x) > q, np.sign(x), 0)), point


def top(v, frac):
    n = int(np.floor(v.size * frac))
    cutoff = np.partition(v.ravel(), -n)[-n]
    best = v > cutoff
    equal = v == cutoff
    return best + (n - best.sum()) / equal.sum() * equal


def stats(p, target, rank=None):
    w = asdist(target)
    if rank is None:
        rank = np.maximum(p[:, :, 0], p[:, :, 1])
        choice = np.sign(p[:, :, 0] - p[:, :, 1])
    else:
        choice = np.sign(rank)
        rank = np.abs(rank)
    # Split ternary ties uniformly.
    best = p == p.max(axis=2, keepdims=True)
    accuracy = (w * best).sum(2) / best.sum(2)
    brier = ((w - p) ** 2).sum(2)
    decision = (0.5 + 0.5 * choice * target) * (target != 0)
    values = [accuracy, brier]
    for fraction in (0.25, 0.5):
        share = top(rank, fraction)
        values.extend([share * decision, share])
    return np.stack(values, axis=2).sum(1)


def cuts(margins, labels):
    # Targeting the observed tie frequency requires no item-level label alignment.
    threshold = np.quantile(abs(margins), (labels == 0).mean(), method="inverted_cdf")
    options = np.unique(np.r_[-0.01, abs(margins)])
    visits = np.where(abs(margins)[None, :] > options[:, None], np.sign(margins), 0)
    best = np.argmax((visits == labels[None, :]).mean(1))
    return threshold, options[best]


def fit(src, ids, choice, test, sources, est):
    vals = np.stack(list(sources.values()), axis=-1)
    y = vals[:, 0] - vals[:, 1]
    dec = 1 - vals[:, 2]
    x = src[ids, choice]
    v = src[test].reshape(-1, src.shape[-1])
    dx = ridge(x, y, v)
    norm = abs(x).mean(0)
    # Mean-centering provides a free intercept for estimating decisiveness.
    pos = ridge(abs(x) - norm, dec - dec.mean(0), abs(v) - norm) + dec.mean(0)
    for i, k in enumerate(sources):
        dist = probability(dx[:, i], pos[:, i]).reshape(len(test), 6, 3)
        est["student_" + k] = (dist, None)


def estimates(groups, x, target, budget=64):
    means = teacher(x)
    features = design(x, identity=False)
    rng = np.random.default_rng(31591)
    all_stats = {}
    for tr, te in folds(groups):
        for j in range(DRAWS):
            ids = rng.choice(tr, budget, replace=False)
            choice = rng.integers(6, size=budget)
            values = target[ids, choice]
            source = {
                "human": asdist(values),
                "shuffled": asdist(rng.permutation(values)),
            }
            source.update({k: v[ids, choice] for k, v in means.items()})
            opts = {k: (v[te], None) for k, v in means.items()}
            opts["all_tie"] = (asdist(np.zeros_like(target[te])), None)
            for key in ("qevent_graded", "qevent_order", "qwen_match", "qpair", "mean"):
                q = x[key]
                raw = q[ids, choice]
                cutoff, best = cuts(raw, values)
                p = q[te]
                opts["tie_share_" + key] = threshold(p, cutoff, p)
                opts["threshold_" + key] = threshold(p, best, p)
                opts["fixed_" + key] = threshold(p, 0.5, p)
                if key == "qevent_graded":
                    source["tie_share"] = asdist(
                        np.where(abs(raw) > cutoff, np.sign(raw), 0)
                    )
                    source["best_threshold"] = asdist(
                        np.where(abs(raw) > best, np.sign(raw), 0)
                    )
            fit(features, ids, choice, te, source, opts)
            for k, (p, score) in opts.items():
                if k not in all_stats:
                    all_stats[k] = np.zeros((len(target), 6))
                all_stats[k][te] += stats(p, target[te], score) / DRAWS
    return all_stats


def summary(group, acc):
    boot = weights(group)

    def metrics(v):
        return np.stack(
            [
                v[..., 0] / 6,
                v[..., 1] / 6,
                v[..., 2] / v[..., 3],
                v[..., 4] / v[..., 5],
            ],
            axis=-1,
        )

    s = {k: metrics(v.mean(0)) for k, v in acc.items()}
    raw = {k: metrics(boot @ v) for k, v in acc.items()}
    ids = [
        "exact_three_way",
        "brier",
        "correct_and_decisive_top25",
        "correct_and_decisive_top50",
    ]
    out = {k: dict(zip(ids, v.round(5))) for k, v in s.items()}
    effect = {}
    for k, v in raw.items():
        margin = raw["student_human"] - v
        lo, hi = np.quantile(margin, [0.025, 0.975], axis=0)
        change = np.stack([s["student_human"] - s[k], lo, hi], axis=1)
        effect[k] = dict(zip(ids, change.round(5).tolist()))
    return {"mean": out, "student_human_minus": effect}


def study(group, x, y):
    return summary(group, estimates(group, x, y))


if __name__ == "__main__":
    gr, y, x, *_ = load()
    Path("tie.json").write_text(json.dumps(study(gr, x, y), indent=2) + "\n")
