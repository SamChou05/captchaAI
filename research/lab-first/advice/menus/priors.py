"""Calibrate class probabilities and an unaided human choice model on 450 training items."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def features(raw, scale):
    # Logit contrasts and probabilities allow the stacking model to combine evidence
    # from classifiers with different confidence scales. Scale based on training photos.
    z = raw - raw.mean(2, keepdims=True)
    u = z / scale[None, :, None]
    p = softmax(u * 2, axis=2)
    return np.concatenate([u, p * 4], axis=1).transpose(0, 2, 1)


def fit(x, y, lam=5):
    nd = x.shape[2]

    def loss(beta):
        v = x @ beta
        prob = softmax(v, axis=1)
        diff = prob - y
        value = (logsumexp(v, axis=1) - (v * y).sum(axis=1)).sum() + lam * np.sum(
            beta**2
        ) / 2
        return value, x.reshape(-1, nd).T @ diff.ravel() + lam * beta

    r = minimize(
        loss,
        np.zeros(nd),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-10, "maxiter": 150},
    )
    assert r.success, r.message
    return r.x


def fit_fold(a, train, dst):
    raw = a["models"].astype(float)
    z = raw[train] - raw[train].mean(2, keepdims=True)
    x = features(raw, z.std((0, 2)))
    label = np.eye(16)[a["gold"][train]]
    pred = x[dst] @ fit(x[train], label)
    counts = a["history"][train].astype(float)
    ann = counts / counts.sum(1, keepdims=True)
    # The extra true-key coefficient captures perceptual information not present in
    # the machine features. Evaluate by integrating over all possible unknown keys.
    xh = np.concatenate([x[train], label[:, :, None]], axis=-1)
    c = fit(xh, ann)
    return softmax(pred, axis=1), x[dst] @ c[:-1], np.repeat(c[-1], dst.sum())


def build():
    a = dict(np.load("inputs.npz"))
    n = len(a["ids"])
    result = [np.zeros((n, 16)), np.zeros((n, 16)), np.zeros(n)]
    for k in range(-1, 5):
        dest = a["fold"] == k
        source = (a["part"] == 0) & ~dest
        fitout = fit_fold(a, source, dest)
        for out, res in zip(result, fitout):
            out[dest] = res
    return dict(zip(["machine", "human", "key_bonus"], result))


if __name__ == "__main__":
    np.savez_compressed("priors.npz", **build())
