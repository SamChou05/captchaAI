"""Window selection from first human events, boundary models and visual motion."""

import numpy as np


def mark_weights(marks, centers, end=4):
    avail = marks <= end
    dist = np.abs(centers[:, None, :] - marks[:, :, None])
    best = dist.argmin(axis=2)
    # No point timestamp recorded in this period. Revert to the fixed center.
    best[~avail] = 4
    vote = np.eye(9)[best]
    vote[np.isnan(marks)] = 0
    n = (~np.isnan(marks)).sum(axis=1)
    return vote.sum(1) / n[:, None], avail.sum(1) / n


def maximum(x):
    mask = x == x.max(1, keepdims=True)
    return mask / mask.sum(1, keepdims=True)


def policies(d):
    center = np.zeros_like(d["centers"])
    center[:, 4] = 1
    score = {"center": center, "uniform_random": np.full_like(center, 1 / 9)}
    for kind in ("action", "generic"):
        for time in [1, 2, 4]:
            score[kind + str(time)] = mark_weights(d[kind], d["centers"], time)[0]
    for t in (1, 2, 4):
        h = score[f"action{t}"]
        score[f"prior{t}"] = (h.sum(0) - h) / (len(h) - 1)
    for model in ["ddm", "csn", "diff"]:
        score[model] = maximum(d[model])
    score["motion"] = maximum(d["motion"][:, :, 0])
    return score
