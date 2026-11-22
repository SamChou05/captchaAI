"""Predict how a different viewer will describe the pace of the same five-second clip."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers import draw_boot, retention, standard

CLASSES = ["slow", "normal", "fast"]
FRACTIONS = [0.2, 0.5, 0.2]
REPS = 128


def matrix(data, kind="all"):
    names = data["names"]
    masks = {
        "all": [not k.startswith("physics") for k in names],
        "visual": [not k.startswith(("prompt", "physics")) for k in names],
        "text": [k.startswith("prompt") for k in names],
        "short": [k.startswith(("qwen_short", "flow_short")) for k in names],
        "specialist": ["log_speed" in k for k in names],
        "extended": np.ones(len(names), dtype=bool),
    }
    return data["features"][:, masks[kind]]


def simplex(values):
    v = np.maximum(values, 1e-8)
    return v / v.sum(axis=-1, keepdims=True)


def split_votes(counts, k, reps=REPS):
    rng = np.random.default_rng(538)
    hints = []
    for c in counts:
        candidates = np.repeat(np.arange(3), c)
        choices = np.argsort(rng.random((reps, len(candidates))), axis=1)[:, :k]
        hints.append(np.eye(3)[candidates[choices]])
    votes = np.stack(hints, axis=1)
    freq = (counts - votes.sum(2)) / (counts.sum(1) - k)[:, None]
    return votes, freq


def fit(x, counts, train, observation=None, targets=None, penalty=10):
    # Ridge fit using exact expected moments of training votes. The target may
    # come from a separate instrument, in which case its sampling is independent.
    z = np.column_stack([np.ones(len(x)), standard(x, train)])
    n = counts[train].sum(1)
    p = counts[train] / n[:, None]
    label = p if targets is None else targets[train]
    design = z[train]
    query = z[~train][None]
    if observation is not None:
        k = observation.shape[2]
        var = p[:, :, None] * np.eye(3) - p[:, :, None] * p[:, None, :]
        vx = var * ((n - k) / (n - 1) / k)[:, None, None]
        mean = p.mean(0)
        scale = np.maximum(np.sqrt(p.var(0) + vx.mean(0).diagonal()), 1e-8)
        design = np.column_stack([design, (p - mean) / scale])
        response = (observation[:, ~train].mean(2) - mean) / scale
        query = np.concatenate(
            [np.broadcast_to(query, (len(response), *query.shape[1:])), response],
            axis=-1,
        )
    gram = design.T @ design
    rhs = design.T @ label
    if observation is not None:
        gram[-3:, -3:] += vx.sum(0) / (scale[:, None] * scale[None, :])
        if targets is None:
            rhs[-3:] -= (var / (n - 1)[:, None, None]).sum(0) / scale[:, None]
    reg = penalty * np.eye(len(gram))
    if observation is not None:
        reg[-3:, -3:] = 10 * np.eye(3)
    reg[0, 0] = 0
    return query @ np.linalg.solve(gram + reg, rhs)


def crossfit(data, x, hints=None, targets=None):
    n = len(data["ids"])
    dim = 3 if targets is None else targets.shape[-1]
    out = np.empty((len(hints) if hints is not None else 1, n, dim))
    for f in np.unique(data["folds"]):
        tr = data["folds"] != f
        out[:, ~tr] = fit(x, data["counts"], tr, hints, targets)
    return simplex(out) if targets is None else out


def raw(d):
    cols = list(d["names"])
    scores = {}
    for name in ("qwen_full", "qwen_short", "qwen_still", "codex_full", "prompt"):
        if name + "_slow" in cols:
            ix = [cols.index(name + "_" + c) for c in CLASSES]
            scores[name] = d["features"][:, ix][None]
    return scores


def results(pred, target, d):
    # Expected sum of squared errors against a single categorical response.
    brier = 1 + (pred**2 - 2 * pred * target).sum(-1)
    mask = pred == pred.max(-1, keepdims=True)
    correct = (mask * target).sum(-1) / mask.sum(-1)
    table = {"brier": brier.mean(), "agree": correct.mean()}
    for i, (key, fraction) in enumerate(zip(CLASSES, FRACTIONS, strict=True)):
        keep = retention(pred[:, :, i], d["folds"], fraction)
        table[key] = float(((keep * target[:, :, i]).sum(1) / keep.sum(1)).mean())
    return table


def run(d, kmax):
    hint, target = split_votes(d["counts"], kmax)
    pred = raw(d)
    pred["random"] = np.full((1, len(d["ids"]), 3), 1 / 3)
    for mode in ("all", "visual", "text", "short", "specialist", "extended"):
        x = matrix(d, mode)
        if not x.shape[1]:
            continue
        pred[mode] = crossfit(d, x)
        for k in [1, 3, 5]:
            if k <= kmax:
                pred[mode + str(k)] = crossfit(d, x, hint[:, :, :k])
    for k in (1, 3, 5):
        if k <= kmax:
            pred["vote_only" + str(k)] = hint[:, :, :k].mean(2)
    return pred, target


def reselect(pred, target, weights, folds, frac):
    # Resample prompt groups, reselecting by the same rounded quota per fold.
    total = np.zeros(len(weights))
    denom = np.zeros(len(weights))
    pred, target = np.broadcast_arrays(pred, target)
    for f in np.unique(folds):
        ix = folds == f
        score = pred[:, ix]
        y = target[:, ix]
        order = np.argsort(-score, axis=1)
        y = np.take_along_axis(y, order, axis=1)
        ranked = np.take_along_axis(score, order, axis=1)
        for j in range(0, len(weights), 24):
            seg = slice(j, j + 24)
            votes = weights[seg, ix]
            count = np.rint(votes.sum(1) * frac)
            w = votes[:, order]
            c = w.cumsum(2, dtype=np.int16)
            idx = np.argmax(c >= count[:, None, None], axis=2, keepdims=True)
            limit = np.take_along_axis(ranked[None], idx, axis=2)
            high = w * (ranked > limit)
            ties = w * (ranked == limit)
            remaining = count[:, None] - high.sum(2)
            selected = (high * y).sum(2) + remaining * (ties * y).sum(2) / np.maximum(
                ties.sum(2), 1
            )
            total[seg] += selected.mean(1)
            denom[seg] += count
    return total / denom


def resample(d, pred, target, w):
    per_clip = (1 + (pred**2 - 2 * pred * target).sum(-1)).mean(0)
    out = {"brier": w @ per_clip / w.sum(1)}
    for i, (name, fraction) in enumerate(zip(CLASSES, FRACTIONS, strict=True)):
        out[name] = reselect(pred[:, :, i], target[:, :, i], w, d["folds"], fraction)
    return out


def summarize(d, forecasts, target, comparisons, boot):
    table = {k: results(v, target, d) for k, v in forecasts.items()}
    intervals = {}
    if boot:
        w = draw_boot(d, boot)
        ordered = {k for pair in comparisons for k in pair}
        estimates = {k: resample(d, forecasts[k], target, w) for k in sorted(ordered)}
        for a, b in comparisons:
            intervals[a + " minus " + b] = {
                k: [
                    table[a][k] - table[b][k],
                    *np.percentile(x - estimates[b][k], [2.5, 97.5]).tolist(),
                ]
                for k, x in estimates[a].items()
            }
    return {"n": len(d["ids"]), "table": table, "intervals": intervals}


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    boot = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    num = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    m = d["counts"].sum(1) > num
    d = {k: v[m] if k != "names" else v for k, v in d.items()}
    pred, target = run(d, num)
    pairs = [("all1", "all"), ("all3", "all"), ("extended1", "extended")]
    if num == 5:
        pairs = [("all5", "all")]
    print(json.dumps(summarize(d, pred, target, pairs, boot), indent=2))
