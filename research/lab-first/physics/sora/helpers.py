"""Common estimands for filtering early Sora clips."""

import numpy as np

SCALE = np.arange(1, 6, dtype=float)
POS = (SCALE >= 4).astype(float)
DRAWS = 256


def moments(d):
    counts = d["counts"]
    freq = counts / counts.sum(1, keepdims=True)
    return freq @ SCALE, freq @ POS


def probes(d, draws=DRAWS, num=5):
    """Randomly permute distinct archived votes within each clip, independently."""
    rng = np.random.default_rng(153)
    samples = []
    for votes in d["counts"]:
        one = np.repeat(SCALE, votes)
        idx = rng.random((draws, len(one))).argsort(axis=1)[:, :num]
        samples.append(one[idx])
    hint = np.stack(samples, axis=1)
    left = d["counts"].sum(1) - num
    target = (d["counts"] @ SCALE - hint.sum(2)) / left
    pos = (d["counts"] @ POS - (hint >= 4).sum(2)) / left
    return hint, target, pos


def feature(d, mode):
    names = d["rating_names"]
    if mode == "visual":
        take = [i not in ("prompt_only", "premise") for i in names]
    elif mode == "text":
        take = [i in ("prompt_only", "premise") for i in names]
    else:
        take = np.ones(len(names), bool)
    return d["ratings"][:, take]


def standard(values, train):
    x = values[train]
    return (values - x.mean(0)) / np.maximum(x.std(0), 1e-8)


def retention(pred, fold, fraction=0.5):
    """Top fraction in each fold with uniform sharing of ties, row per draw."""
    out = np.zeros_like(pred, dtype=float)
    for f in np.unique(fold):
        vals = pred[:, fold == f]
        n = round(vals.shape[1] * fraction)
        low = np.partition(vals, -n, axis=1)[:, [-n]]
        ties = vals == low
        upper = vals > low
        mass = (n - upper.sum(1, keepdims=True)) / ties.sum(1, keepdims=True)
        out[:, fold == f] = upper + mass * ties
    return out


def quality(keep, target):
    return (keep * target).sum(1) / keep.sum(1)


def draw_boot(d, count):
    """Cluster-bootstrap within evaluation fold by prompt, including repeats."""
    rng = np.random.default_rng(42)
    weights = np.zeros((count, len(d["ids"])), np.int16)
    for f in np.unique(d["folds"]):
        pts = d["folds"] == f
        ids, ix = np.unique(d["groups"][pts], return_inverse=True)
        samples = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), count)
        weights[:, pts] = samples[:, ix]
    return weights


def boot_mean(d, values, truth, weights):
    # Re-select the top half within each evaluation fold for each cluster draw.
    values, truth = np.broadcast_arrays(values, truth)
    sums = np.zeros(len(weights))
    for f in np.unique(d["folds"]):
        ix = d["folds"] == f
        w = weights[:, ix]
        score, target = values[:, ix], truth[:, ix]
        order = np.argsort(-score, axis=1)
        ranked = np.take_along_axis(score, order, axis=1)
        tied = np.any(ranked[:, 1:] == ranked[:, :-1])
        y = np.take_along_axis(target, order, axis=1)
        for start in range(0, len(w), 32):
            sample = w[start : start + 32]
            expansion = sample[:, order]
            cumulative = np.cumsum(expansion, axis=2, dtype=np.int16)
            limit = sample.sum(1)[:, None, None] * 0.5
            if tied:
                index = np.argmax(cumulative >= limit, axis=2, keepdims=True)
                lower = np.take_along_axis(ranked[None], index, axis=2)
                best = ranked > lower
                ties = ranked == lower
                needed = limit - (expansion * best).sum(axis=2, keepdims=True)
                share = needed / (expansion * ties).sum(axis=2, keepdims=True)
                selected = expansion * (best + share * ties)
            else:
                selected = np.minimum(
                    expansion, np.maximum(0, limit - (cumulative - expansion))
                )
            sums[start : start + 32] += (selected * y).sum(axis=2).mean(axis=1)
    return sums / (weights.sum(1) * 0.5)


def measure(d, pred, target, pos):
    mask = retention(pred, d["folds"])
    trial = quality(mask, target)
    return {
        "retained_mean": trial.mean(),
        "retained_positive": quality(mask, pos).mean(),
        "score_mse": ((pred - target) ** 2).mean(),
        "trial_p10_p90": np.percentile(trial, [10, 90]).tolist(),
    }
