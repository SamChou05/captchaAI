"""Reduce endpoint-compatible routes to a few visually distinct options."""

import numpy as np

from common import arc, sample
from route import candidates


def diverse(forward, backward, limit=4):
    selected = []
    shapes = []
    for option in candidates(forward, backward):
        path = option["path"]
        shape = sample(path, np.linspace(0, 1, 51) * arc(path)[-1])
        if any(np.linalg.norm(shape - q, axis=1).mean() < 12 for q in shapes):
            continue
        selected.append(option)
        shapes.append(shape)
        if len(selected) == limit:
            break
    return selected
