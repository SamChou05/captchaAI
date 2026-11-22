"""Empirical Bayes linear update from 10 original ratings plus new votes."""

import numpy as np

from priors import POS, project


def covariance(y, n, p):
    # Correct the covariance of empirical response frequencies for sample noise.
    c = y[..., None] * np.eye(5)[None, :, :] - y[..., None] * y[:, None, :]
    correction = c / (n - 1)[:, None, None]
    within = (c + correction).mean(0)
    dif = y - p
    between = dif.T @ dif / len(n) - correction.mean(0)
    # Project to the positive semidefinite cone.
    l, v = np.linalg.eigh(between)
    between = (v * np.maximum(l, 0)) @ v.T
    return between, within


def learn(d, prior):
    # Compute within/between on the training items using their inner OOF priors.
    outside, inside, _ = prior
    states = []
    base = np.zeros_like(outside)
    for f in range(5):
        train = d["folds"] != f
        v = d["freq"][train]
        n = d["n"][train]
        base[~train] = v.mean(0)
        global_ = np.broadcast_to(v.mean(0), v.shape)
        states.append((covariance(v, n, inside[f]), covariance(v, n, global_)))
    return outside, base, states


def gain_matrix(b, w, n):
    return np.linalg.pinv(b + w / n, rcond=1e-9) @ b


def matrices(b, w, k):
    ten = gain_matrix(b, w, 10)
    total = gain_matrix(b, w, 10 + k)
    remainder = b - b @ ten
    g = remainder @ POS / (POS @ (remainder + w / k) @ POS)
    return ten, total, g


def predict(prior, global_, cov, a, b, k):
    # Before clipping onto the simplex, full updates combine sufficient
    # histograms. A binary-only new response updates by scalar projection.
    B, W = cov[0]
    ten, total, g = matrices(B, W, k)
    screen = a / 10
    union = (a + b) / (10 + k)
    start = prior + (screen - prior) @ ten
    known = start + ((b / k - start) @ POS)[:, None] * g
    fresh = prior + (union - prior) @ total
    b0, w0 = cov[1]
    base = global_ + (screen - global_) @ gain_matrix(b0, w0, 10)
    nxt = global_ + (union - global_) @ gain_matrix(b0, w0, 10 + k)
    return dict(
        auto=np.broadcast_to(prior, start.shape),
        sample10=screen,
        sample_new=union,
        global10=project(base),
        global_new=project(nxt),
        auto10=project(start),
        binary=project(known),
        numeric=project(fresh),
    )
