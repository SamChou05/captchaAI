"""Estimate portable user preferences through same-person covariance of image choices."""

import numpy as np
from scipy.optimize import brentq, nnls
from scipy.special import ndtri

from marginal import unit

NAMES = [
    "identical_style",
    "collection_endpoint",
    "pipeline_endpoint",
    "color_vector",
    "vision_difference",
    "brightness",
    "contrast",
    "saturation",
    "red_green",
    "yellow_blue",
    "detail",
    "population",
]
PENALTY = 16
NODES, WEIGHTS = np.polynomial.legendre.leggauss(8)


def cov(p, q, r):
    # Binary covariance from a Gaussian copula with prescribed marginals.
    a, b = ndtri(p), ndtri(q)
    out = np.zeros_like(a + b)
    for node, w in zip(NODES, WEIGHTS):
        z = (1 + node) * r / 2
        v = 1 - z * z
        out += w * np.exp(-(a * a - 2 * z * a * b + b * b) / (2 * v)) / np.sqrt(v)
    return out * r / (4 * np.pi)


class Kernel:
    def __init__(self, d, prior, valid, n):
        self.data = d
        self.p = prior
        self.std = np.sqrt(prior * (1 - prior))
        a = d["delta"][:, :6]
        self.preferences = np.tanh(
            a / np.maximum(np.mean(np.abs(a[valid]), axis=0), 1e-6)
        )
        self.color = unit(self.preferences)
        w = prior[valid]

        def repeat(coef):
            return np.average(
                w * w + (1 - w) ** 2 + 2 * cov(w, w, coef), weights=n[valid]
            )

        self.r = (
            brentq(lambda value: repeat(value) - 0.743, 0, 0.99)
            if repeat(0) < 0.743
            else 0.0
        )

    def features(self, i, j):
        d = self.data
        lo, hi = d["lo"], d["hi"]
        endpoints = (
            (lo[i] == lo[j]).astype(float)
            + (hi[i] == hi[j])
            - (hi[i] == lo[j])
            - (lo[i] == hi[j])
        ) * 0.5
        return np.column_stack(
            [
                d["style"][i] == d["style"][j],
                endpoints * (d["c"][i] == d["c"][j]),
                endpoints * (d["family"][i] == d["family"][j]),
                (self.color[i] * self.color[j]).sum(axis=1),
                (d["dx"][i] * d["dx"][j]).sum(axis=1),
                self.preferences[i] * self.preferences[j],
                np.tanh(5 * (self.p[i] - 0.5)) * np.tanh(5 * (self.p[j] - 0.5)),
            ]
        )

    def synthetic(self, x, i, j, scale=0.5):
        similarity = x[:, 2] * 0.45 + x[:, 3] * 0.35 + x[:, 4] * 0.2
        return cov(self.p[i], self.p[j], self.r * scale * similarity) / (
            self.std[i] * self.std[j]
        )

    def targets(self, i, j, y, z):
        return (y - self.p[i]) * (z - self.p[j]) / (self.std[i] * self.std[j])


def fit(x, y, n=None, prior=None):
    if n is None:
        n = len(y)
    factor = np.sqrt(n / len(y))
    dim = x.shape[1]
    if prior is None:
        prior = np.zeros(dim)
    root = np.sqrt(PENALTY)
    a = np.vstack((x * factor, np.eye(dim) * root))
    b = np.r_[y * factor, prior * root]
    beta = nnls(a, b)[0]
    # Unit diagonal plus independent noise makes support matrices invertible.
    return beta * (0.8 / max(0.8, beta.sum()))


def historical_pairs(d, users, valid):
    rng = np.random.default_rng(741)
    events = []
    for u in users:
        pair = d["pair"][u]
        y = d["label"][u]
        group = d["g"][pair]
        eligible = (pair >= 0) & (y >= 0) & valid[pair]
        a, b = np.where(
            np.triu(
                eligible[:, None]
                & eligible[None, :]
                & (group[:, None] != group[None, :]),
                1,
            )
        )
        if len(a) > 128:
            idx = rng.choice(len(a), 128, replace=False)
            a = a[idx]
            b = b[idx]
        if len(a):
            events.append(np.stack([pair[a], pair[b], y[a], y[b]], axis=1))
    return np.vstack(events).T


def permutations(d, i, j):
    # Preserve the complete multiset of first records and second records.
    # Rotate second records within their category, pooling singleton strata.
    rng = np.random.default_rng(847)
    groups = [np.flatnonzero(d["c"][j] == c) for c in set(d["c"][j])]
    rare = [v for v in groups if len(v) == 1]
    groups = [v for v in groups if len(v) > 1]
    if rare:
        groups[0] = np.concatenate([groups[0], *rare])
    for _ in range(24):
        order = np.empty(len(j), int)
        for members in groups:
            seq = rng.permutation(members)
            order[seq] = np.roll(seq, 1)
        assert np.all(order != np.arange(len(j)))
        yield order


def learn(kernel, history, suppliers, valid):
    d = kernel.data
    hi, hj, a, b = historical_pairs(d, history, valid)
    hx = kernel.features(hi, hj)
    hy = kernel.targets(hi, hj, a, b)
    models = {}
    hist = models["historical"] = fit(hx, hy)
    i, j = d["pair"][suppliers, :2].T
    a, b = d["label"][suppliers, :2].T
    x = kernel.features(i, j)
    y = kernel.targets(i, j, a, b)
    assert len(y) == 128
    models["linked128"] = fit(x, y)
    syn = models["synthetic128"] = fit(x, kernel.synthetic(x, i, j))
    models["synthetic_plus128"] = fit(x, y, prior=syn)
    models["history_teacher128"] = fit(x, x @ hist)
    models["hist_update"] = fit(np.vstack([hx, x]), np.r_[hy, y])
    models["hist_10pct"] = 0.9 * hist + 0.1 * models["linked128"]
    feats = []
    labels = []
    for idx in permutations(d, i, j):
        mask = d["g"][i] != d["g"][j[idx]]
        feats.append(kernel.features(i[mask], j[idx][mask]))
        labels.append(kernel.targets(i[mask], j[idx][mask], a[mask], b[idx][mask]))
    models["shuffled128"] = fit(np.vstack(feats), np.concatenate(labels), 128)
    return models, {
        "history_pairs": len(hy),
        "supplier_same_style": int((d["style"][i] == d["style"][j]).sum()),
        "repeat_r": kernel.r,
    }


def functions(kernel, models, i, j):
    x = kernel.features(i, j)
    name = list(models)
    p = x @ np.stack(list(models.values())).T
    for k, val in [
        ("repeat_style", 0.20 * x[:, 0]),
        ("synthetic", kernel.synthetic(x, i, j)),
        ("synthetic_full", kernel.synthetic(x, i, j, scale=1)),
    ]:
        name.append(k)
        p = np.column_stack((p, val))
    return name, p


def predict(kernel, models, support, choice, query, privileged):
    k = support.shape[1]
    names, rho = functions(kernel, models, support.reshape(-1), np.repeat(query, k))
    m = len(names)
    qmat = rho.reshape(len(query), k, m).transpose(2, 0, 1)
    matrix = np.broadcast_to(np.eye(k)[None, None], (m, len(query), k, k)).copy()
    for a in range(k):
        for b in range(a):
            _, values = functions(kernel, models, support[:, a], support[:, b])
            matrix[:, :, a, b] = matrix[:, :, b, a] = values.T
    assert np.min(np.linalg.eigvalsh(matrix)) > 0.05
    p = kernel.p
    output = {"population": p[query], "exact_marginal": privileged[query]}

    def project(prior, size, use=choice):
        std = np.sqrt(prior * (1 - prior))
        delta = (use - prior[support]) / std[support]
        weights = np.linalg.solve(matrix[:, :, :size, :size], qmat[:, :, :size, None])[
            ..., 0
        ]
        return np.clip(
            prior[query] + std[query] * np.sum(weights * delta[:, :size], axis=-1),
            0.001,
            0.999,
        )

    for size in range(1, k + 1):
        base = project(p, size)
        more = project(privileged, size)
        for idx, name in enumerate(names):
            output[f"{name}_{size}"] = base[idx]
            if name in ("historical", "linked128", "synthetic"):
                output[f"exact_{name}_{size}"] = more[idx]
    # Record counterfactual predictions to analytically integrate a different
    # person's first vote on exactly the same reference. No outcomes in features.
    for order in (0, 1):
        fake = project(p, 1, np.full_like(choice, order))
        for name in ("linked128", "historical", "synthetic"):
            output[f"donor_{name}_{order}"] = fake[names.index(name)]
    return output
