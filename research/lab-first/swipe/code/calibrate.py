"""Fit scoring parameters using only the selected training gestures."""

import json
import sys

import numpy as np
from scipy.optimize import minimize

from synth import OUT

FIXED = np.array([1.0, 2.488, 1.5])


def terms_for(layout):
    vocab = json.loads((OUT / f"{layout}_vocab.json").read_text())
    return list(vocab), np.array(list(vocab.values()))


def features(layout, ids, values):
    words, freq = terms_for(layout)
    length = np.array(list(map(len, words)))[ids]
    return np.stack((values / (length**0.105), length, freq[ids]), axis=-1)


def data(layout, source):
    d = np.load(OUT / f"{layout}_{source}_encode.npz")
    ids, value = d["ids"], d["values"]
    n = int((ids >= 0).sum(axis=1).max())
    ids = ids[:, :n]
    x = features(layout, ids, value[:, :n])
    return x, ids == d["ys"][:, None]


def fit(x, y, prior):
    ok = y.any(axis=1)
    if not np.any(ok):
        return prior.copy()
    f = x[ok]
    f = f - f[y[ok]][:, None, :]

    def obj(w):
        z = f @ w
        peak = z.max(axis=1)
        exps = np.exp(z - peak[:, None])
        den = exps.sum(axis=1)
        p = exps / den[:, None]
        penalty = w - prior
        val = (np.log(den) + peak).mean() + 0.005 * sum(penalty**2)
        grad = np.einsum("ij,ijk->k", p, f) / len(f) + 0.01 * penalty
        return val, grad

    out = minimize(
        obj, prior, jac=True, method="L-BFGS-B", bounds=[(0.01, 3), (0, 8), (0, 4)]
    )
    return out.x


def score(d, w):
    f, y = d
    vals = f @ w
    idx = np.argsort(-vals, axis=1, kind="stable")[:, :3]
    hit = np.take_along_axis(y, idx, axis=1)
    return np.stack([hit[:, 0], hit.any(axis=1)], axis=1)


def reference():
    return fit(*data("qwerty", "reference"), FIXED)


def indices(seed=63729):
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(192, 64, replace=False) for _ in range(100)])


def run(layout, reference, training=None):
    if training is None:
        training = layout
    test = data(layout, "test")
    human = data(training, "human")
    geom = data(training, "geometry")
    resid = data(training, "residual")
    baseline = score(test, reference)
    stats = {
        "test_beam_recall": test[1].any(axis=1).mean(),
        "lexicon_size": len(terms_for(layout)[0]),
        "reference_weights": reference.tolist(),
    }
    pred = {"reference": baseline[None], "published": score(test, FIXED)[None]}
    for kind, d in [("human", human), ("geometry", geom), ("residual", resid)]:
        stats[kind + "_train_accuracy"] = score(d, reference)[:, 0].mean()
        stats[kind + "_train_recall"] = d[1].any(axis=1).mean()
        for n in [1] if kind == "human" else [1, 8]:
            weights = []
            values = []
            key = kind if n == 1 else kind + "8"
            for draw, pick in enumerate(indices()):
                if kind != "human":
                    opts = [draw % 8] if n == 1 else np.arange(8)
                    pick = (pick[:, None] * 8 + np.array(opts)).flatten()
                coeff = fit(d[0][pick], d[1][pick], reference)
                weights.append(coeff)
                values.append(score(test, coeff))
            stats[key + "_weights"] = np.mean(weights, axis=0).tolist()
            pred[key] = np.stack(values)
        print(layout, kind, "ready", flush=True)
    np.savez_compressed(
        OUT / f"{layout}_calibration.npz", metadata=json.dumps(stats), **pred
    )


if __name__ == "__main__":
    w = reference()
    for layout in sys.argv[1:] or ("german", "azerty", "spanish"):
        run(layout, w)
