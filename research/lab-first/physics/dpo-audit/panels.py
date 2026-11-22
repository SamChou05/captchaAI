"""Exact replication with two disjoint rater panels on the sparsely repeated pairs."""

from itertools import combinations, product

import numpy as np

from data import build, load, save_json
from heldout import MARGINS, interval


def profiles(xs, ys, k, shared):
    x = []
    y = []
    bits = {u: 1 << i for i, u in enumerate(sorted(set(xs) | set(ys)))}
    assert len(bits) < 32
    for q, v in [(xs, x), (ys, y)]:
        for group in combinations(q, k):
            key = sum(bits[u] for u in group)
            z = sum(sum(q[u]) for u in group)
            v.append((key, z))
    result = [
        (ax | ay, dx - dy)
        for (ax, dx), (ay, dy) in product(x, y)
        if not shared or ax & ay
    ]
    if not result:
        return None
    return np.array(result, dtype=np.int64).T


def hist(left, right, size, shared):
    a = profiles(left, right, size, shared)
    if a is None:
        return
    mask, diff = a
    ix = diff + 12 * size
    bins = 24 * size + 1
    joint = np.zeros((bins, bins))
    for start in range(0, len(mask), 64):
        ok = mask[start : start + 64, None] & mask[None, :] == 0
        vals = bins * ix[start : start + 64, None] + ix[None, :]
        joint += np.bincount(vals[ok], minlength=bins * bins).reshape(bins, bins)
    if joint.sum() == 0:
        return
    assert np.array_equal(joint, joint.T)
    time = np.arange(-12 * size, 12 * size + 1) / size
    return joint / joint.sum(), time


def results(data):
    mass, scale = data
    first = scale[:, None]
    second = scale[None, :]
    correct = (first * second) > 0
    tie = second == 0
    out = {}
    for v in MARGINS:
        valid = (np.abs(first) >= v) & (first != 0)
        repeat = (np.abs(second) >= v) & (second != 0)
        use = mass * valid
        out[v] = [
            use.sum(),
            (use * correct).sum(),
            (use * tie).sum(),
            (use * repeat * correct).sum(),
            (use * repeat * ~correct).sum(),
        ]
    return out


def aggregate(records):
    prompts, ix = np.unique([r[0] for r in records], return_inverse=True)
    rng = np.random.default_rng(579)
    w = rng.multinomial(len(prompts), np.ones(len(prompts)) / len(prompts), size=5000)
    w = np.vstack([np.ones(len(prompts)), w])[:, ix]
    w = w / w.sum(1, keepdims=True)
    out = dict(pairs=len(records), prompts=len(prompts), arms={})
    for k in [1, 2]:
        for v in MARGINS:
            vec = np.stack([r[k][v] for r in records])
            mass, win, tie, confirm, rev = (w @ vec).T
            with np.errstate(invalid="ignore"):
                score = (win + 0.5 * tie) / mass
            out["arms"][f"{k}@{v}"] = dict(
                yield_=mass[0],
                accuracy=interval(score),
                win=win[0] / mass[0],
                tie=tie[0] / mass[0],
                confirm_margin=confirm[0] / mass[0],
                reverse_margin=rev[0] / mass[0],
            )
    return out


def main():
    scores, _, display = build(load())
    result = {}
    for name, shared in [("co_displayed", False), ("co_rater_in_each", True)]:
        records = []
        for a, b in display:
            if min(len(scores[a]), len(scores[b])) < 4:
                continue
            kwargs = (scores[a], scores[b])
            v = hist(*kwargs, 2, shared)
            if v is not None:
                u = hist(*kwargs, 1, shared)
                records.append((a[0], results(u), results(v)))
        result[name] = aggregate(records)
    save_json("panels.json", result)


if __name__ == "__main__":
    main()
