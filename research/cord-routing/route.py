"""Construct, select and measure routes from endpoint-seeded HANDLOOM predictions."""

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial.distance import cdist

from common import arc, lookup, sample

# Positions on the outer portions of each route, excluding center and stubs.
OUTER = np.r_[np.linspace(0.1, 0.3, 41), np.linspace(0.7, 0.9, 41)]


def resample(path, step):
    return sample(path, np.arange(0, arc(path)[-1] + 0.01, step))


def central_positions(path):
    length = arc(path)[-1]
    return np.arange(0.35 * length, 0.65 * length + 0.1)


def central(path):
    return sample(path, central_positions(path))


def candidates(forward, reverse):
    """Join two inward traces where they agree across a 24px span."""
    spacing = 6
    f = resample(forward, spacing)
    r = resample(reverse, spacing)
    # Windows are five points centered at each possible join. Reverse the
    # window in r so that both windows describe the same direction of travel.
    offsets = np.arange(-2, 3)
    fi = np.arange(2, len(f) - 2)
    ri = np.arange(2, len(r) - 2)
    window_f = f[fi[:, None] + offsets].reshape(len(fi), -1)
    window_r = r[ri[:, None] - offsets].reshape(len(ri), -1)
    seam = cdist(window_f, window_r) / np.sqrt(len(offsets))
    # Add 0.5px of penalty per 100px of travel to discourage extra loops.
    costs = seam + 0.005 * spacing * (fi[:, None] + ri[None, :])
    joins = np.argwhere(costs == minimum_filter(costs, size=7, mode="nearest"))
    joins = joins[np.argsort(costs[joins[:, 0], joins[:, 1]], kind="stable")]
    allowed_gap = max(24, seam.min() + 12)
    options = []
    for i, j in joins:
        if options and seam[i, j] > allowed_gap:
            continue
        path = np.concatenate((f[: fi[i] + 1], r[: ri[j] + 1][::-1]))
        options.append(
            {
                "prior": costs[i, j],
                "seam": seam[i, j],
                "path": path,
                "mid": central(path),
            }
        )
    return options


def pick(options, point):
    """Use a click near the middle of the cable, tolerating 12 pixels of error."""

    def cost(route):
        distance = np.linalg.norm(route["mid"] - point, axis=1).min()
        return route["prior"] + max(0, distance - 12)

    return min(options, key=cost)


def stroke_from_click(options, point):
    """Infer a 24px directed stub from a click and a specialist proposal."""
    path = pick(options, point)["path"]
    s = central_positions(path)
    at = s[np.argmin(np.linalg.norm(sample(path, s) - point, axis=1))]
    return sample(path, at + np.array([-12, 0, 12]))


def midstroke(i, which):
    """Stitch endpoint and center runs, trimming their shared 24px stroke."""
    left = candidates(lookup(i, "fwd"), lookup(i, which + "_back"))[0]["path"]
    right = candidates(lookup(i, which + "_fwd"), lookup(i, "back"))[0]["path"]
    return np.vstack((left[:-2], right[2:]))


def assess(path, truth):
    length = arc(path)[-1]
    true_length = arc(truth)[-1]
    pred = sample(path, OUTER * length)
    target = sample(truth, OUTER * true_length)
    errors = np.linalg.norm(target - pred, axis=1)
    # Ignore ordering in the supplementary coverage and precision metrics.
    coverage = cdist(target, resample(path, 2.0)).min(axis=1)
    precision = cdist(pred, resample(truth, 2.0)).min(axis=1)
    return {
        "ordered_12": (errors <= 12).mean(),
        "ordered_24": (errors <= 24).mean(),
        "mean_ordered_px": errors.mean(),
        "coverage_8": (coverage <= 8).mean(),
        "precision_8": (precision <= 8).mean(),
        "length_error_frac": abs(1 - length / true_length),
    }
