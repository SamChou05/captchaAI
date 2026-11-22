"""Equal-photo group support, paired intervals and top-quartile selection."""

import numpy as np

from autobits import NAMES


def weighted_truth(test, panels, bootstrap, key="bit", joint=True):
    rng = np.random.default_rng(8937)
    n = len(test)
    worker = []
    labels = []
    for item in test:
        worker.append(np.concatenate([item["people"][k]["worker"] for k in panels]))
        labels.append(np.concatenate([item["people"][k][key] for k in panels]))
    m = 1 + max(v.max() for v in worker)
    p = rng.multinomial(n, np.full(n, 1 / n), bootstrap)
    weight = np.vstack([np.ones(n), p]).astype("int16")
    w = (
        rng.exponential(size=(bootstrap + 1, m))
        if joint
        else np.ones((bootstrap + 1, m))
    )
    w[0] = 1
    vals = []
    for wi, yi in zip(worker, labels):
        u = w[:, wi]
        vals.append((u @ yi) / u.sum(1, keepdims=True))
    y = np.stack(vals, 1)
    return y, weight


def top(p, y, w):
    # Average yield over 100 matched draws. Rerank each bootstrap sample, splitting ties fractionally.
    n = p.shape[1]
    mass = n // 4
    rank = np.argsort(-p, axis=1)
    val = np.take_along_axis(p, rank, axis=1)
    out = []
    for start in range(0, len(w), 24):
        weight = w[start : start + 24, rank]
        upto = np.cumsum(weight, axis=-1, dtype="int16")
        pos = np.argmax(upto >= mass, axis=-1, keepdims=True)
        bound = np.take_along_axis(val[None], pos, axis=-1)
        above = val[None] > bound
        same = val[None] == bound
        fraction = (mass - (weight * above).sum(-1)) / (weight * same).sum(-1)
        keep = (above + fraction[..., None] * same) * weight
        t = y[start : start + 24, rank]
        out.extend(((t * keep).sum(-1) / mass).mean(1))
    return np.array(out)


def score(p, y, w):
    # Average per-person Brier loss within each image, then average images and training draws.
    brier = ((p * p).mean(0)[None] - 2 * p.mean(0)[None] * y + y) * w
    return dict(brier=brier.mean(1), yield_pct=100 * top(p, y, w))


def describe(rows, panels):
    people = [r["people"][k] for r in rows for k in panels]
    worker = np.concatenate([r["worker"] for r in people])
    bits = np.concatenate([r["bit"] for r in people])
    strict = np.concatenate([r["strict"] for r in people])
    initial = np.concatenate([r["initial"] for r in people])
    assert np.all(np.diff(bits, axis=1) <= 0) and np.all(strict <= bits)
    return dict(
        photos=len(rows),
        workers=int(np.unique(worker).size),
        reviews=len(worker),
        nonempty=int(initial[:, 1].sum()),
        first_selected=int(initial[:, 0].sum()),
        valid_pairs=sum(bool(v["valid_pair"]) for v in rows),
        positive_counts=dict(zip(NAMES, bits.sum(0).astype(int).tolist())),
        strict_counts=dict(zip(NAMES, strict.sum(0).astype(int).tolist())),
        support=weighted_truth(rows, panels, 0)[0].mean(1).ravel().tolist(),
    )


def interval(x):
    return [round(v, 7) for v in np.r_[x[0], np.quantile(x[1:], [0.025, 0.975])]]
