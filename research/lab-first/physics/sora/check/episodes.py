"""Enumerate the exact distribution of disjoint screen and response histograms."""

import itertools
import math
from functools import lru_cache

import numpy as np


@lru_cache(None)
def choose(n):
    return np.array(
        [[math.comb(i, j) for j in range(n + 1)] for i in range(n + 1)], float
    )


@lru_cache(None)
def histograms(k):
    # Stars and bars in five named categories.
    markers = np.array(
        [(-1, *group, k + 4) for group in itertools.combinations(range(k + 4), 4)]
    )
    return np.diff(markers, axis=1) - 1


def episodes(counts, k):
    n = int(np.sum(counts))
    samples = histograms(10)
    votes = histograms(k)
    C = choose(n)
    take = (samples <= counts).all(1)
    samples = samples[take]
    rem = counts - samples
    screen = C[counts, samples].prod(1) / C[n, 10]
    cond = C[rem[:, None, :], votes[None, :, :]].prod(2) / C[n - 10, k]
    a, b = np.nonzero(cond)
    w = screen[a] * cond[a, b]
    np.testing.assert_allclose(w.sum(), 1, atol=1e-12, rtol=0)
    rest = counts - samples[a] - votes[b]
    assert np.all(rest >= 0)
    return samples[a], votes[b], rest / (n - 10 - k), w
