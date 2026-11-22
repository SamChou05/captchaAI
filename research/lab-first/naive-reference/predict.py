"""Strong, nested selection model over frozen investigator and released model features."""

import numpy as np


def features(rows):
    blocks = {name: [] for name in ("fresh", "public", "neighbors", "length")}
    for r in rows:
        t = r["target"]
        top = r["rank"][0] == t
        blocks["fresh"].append(
            [
                r["aware"],
                int(top),
                int(t in r["rank"]),
                r["certainty"] * (1 if top else -1),
            ]
        )

        def scores(p):
            return [p[t], p[t] - max(p[:t] + p[t + 1 :])]

        blocks["public"].append(
            sum([scores(r["clip"])] + [scores(v) for v in r["reported"].values()], [])
        )
        blocks["neighbors"].append(
            sum([scores(v) for v in r["historical"].values()], [])
        )
        blocks["length"].append([np.log1p(r["words"]), np.log1p(r["chars"])])
    return {k: np.array(v) for k, v in blocks.items()}


def candidates(blocks, train):
    kernels = {}
    for key, a in blocks.items():
        x = a - a[train].mean(0)
        gram = x @ x.T
        kernels[key] = gram / max(np.diag(gram)[train].mean(), 1.0e-9)
    for spec in [
        "fresh length",
        "public length",
        "neighbors length",
        "fresh public length",
        "fresh neighbors length",
        "fresh public neighbors length",
    ]:
        k = sum(kernels[b] for b in spec.split()) / len(spec.split())
        yield spec, k
        if "neighbors" in spec and "fresh" in spec:
            d = np.diag(k)
            yield spec + " rbf", np.exp(-0.5 * (d[:, None] + d[None, :] - 2 * k))


def smooth(blocks, train, test):
    names = []
    weights = []
    for spec, k in candidates(blocks, train):
        means = k[:, train].mean(1)
        k = k - means[:, None] - means[None, :] + np.mean(means[train])
        val, vec = np.linalg.eigh(k[np.ix_(train, train)])
        tmp = k[np.ix_(test, train)] @ vec
        for penalty in (0.25, 2, 16):
            w = (tmp / (val + penalty)) @ vec.T
            w += 1 / len(train) - w.mean(axis=1, keepdims=True)
            names.append((spec, penalty))
            weights.append(w)
    return np.stack(weights), names


class Model:
    def __init__(self, rows, features_fn=features):
        blocks = features_fn(rows)
        folds = np.array([r["target"] % 4 for r in rows])
        norms = np.array([r["norm"] for r in rows])
        self.weights = []
        for fold in range(4):
            te = np.where(folds == fold)[0]
            tr = np.where(~np.isin(norms, norms[te]))[0]
            out, names = smooth(blocks, tr, te)
            inner = np.zeros((len(names), len(tr), len(tr)))
            for g in set(folds[tr]):
                b = np.where(folds[tr] == g)[0]
                a = np.where(~np.isin(norms[tr], norms[tr[b]]))[0]
                inner[:, b[:, None], a] = smooth(blocks, tr[a], tr[b])[0]
            self.weights.append((tr, te, out, inner))
        self.names = names

    def extra(self, tr, te):
        return np.empty((0, len(tr))), np.empty((0, len(te)))

    def predict(self, y, n):
        p = np.empty(len(y))
        weights = {k: np.empty(len(y)) for k in (1, 3)}
        for tr, te, out, inn in self.weights:
            h = y[tr].copy()
            h[n[tr] == 0] = h[n[tr] > 0].mean()
            a, b = self.extra(tr, te)
            val = np.concatenate([np.clip(inn @ h, 0, 1), a])
            idx = np.argsort(np.mean((val[:, n[tr] > 0] - h[n[tr] > 0]) ** 2, axis=1))[
                :3
            ]
            q = val[idx].mean(axis=0)
            p[te] = np.concatenate([np.clip(out @ h, 0, 1), b])[idx].mean(axis=0)
            keep = n[tr] >= 4
            l = h[keep]
            size = n[tr][keep]
            e = (q[keep] - l) ** 2
            var = l * (1 - l)
            for k, w in weights.items():
                den = (e + var * (size - k) / (k * (size - 1))).sum()
                w[te] = np.clip((e - var / (size - 1)).sum() / max(den, 1e-10), 0, 1)
        return p, weights
