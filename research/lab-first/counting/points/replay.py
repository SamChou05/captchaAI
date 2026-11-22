"""Offline deletion of visible anchors from an unmarked click set."""

import random

import numpy as np

from penguins import assign, points


def layout(row, m):
    n = len(row["ref"])
    seq = list(range(n))
    random.Random(row["id"]).shuffle(seq)
    return seq[:m], seq[m:]


def residual(clicks, anchors, r):
    clicks = points(clicks)
    consumed = assign(clicks, anchors, r)[0]
    return np.delete(clicks, consumed, axis=0)


def single_point(clicks, reference, hidden, shown, radius):
    """One new point after a count gate and an optional hidden anchor."""
    rem = residual(clicks, reference[shown], radius)
    if len(rem) != len(hidden):
        return None
    if len(hidden) == 2:
        # hidden[1] is known to the collector; hidden[0] stays secret.
        dist = np.linalg.norm(rem - reference[hidden[1]], axis=1)
        if dist.min() > radius:
            return None
        return rem[1 - dist.argmin()]
    assert len(hidden) == 1
    return rem[0]


def replay(rows):
    records = {m: [] for m in (0, 1, 2)}
    for row in rows:
        ref = points(row["ref"])
        radius = row["rad"]
        for m, values in records.items():
            hidden, shown = layout(row, m)
            for clicks in row["observers"]:
                rem = residual(clicks, ref[shown], radius)
                count = len(rem) == m
                exact = count and len(assign(rem, ref[hidden], radius)[0]) == m
                proposed = single_point(clicks, ref, hidden, shown, radius) if m else None
                passed = proposed is not None
                accurate = passed and np.linalg.norm(proposed - ref[hidden[0]]) <= radius
                values.append((count, exact, passed, accurate))
    result = {}
    for k, v in records.items():
        count, exact, passed, accurate = np.sum(v, axis=0).tolist()
        result[k] = dict(
            trials=len(v),
            count_pass=count,
            exact_set=exact,
            offer_new_point=passed,
            usable_new_point=accurate,
        )
    return result
