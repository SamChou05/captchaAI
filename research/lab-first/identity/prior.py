"""Human feedback for ranking edited results by resemblance to an original."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
from scipy.stats import hypergeom
from sklearn.ensemble import HistGradientBoostingRegressor


def prediction_accuracy(y, pred):
    return 0.5 + np.sign(pred - 0.5) * (y - 0.5)


def fraction(d):
    return d["counts"][:, 0] / d["counts"].sum(1)


def split(d):
    sources = np.unique(d["photos"])
    groups = np.random.default_rng(34502).permutation(len(sources)) % 5
    return groups[np.searchsorted(sources, d["photos"])]


def features(d):
    delta = d["a"] - d["b"]
    raw = {str(name): x for name, x in zip(d["names"], delta.T)}
    identity = [
        k
        for k in ["sface", "sface_original_align", "arc", "arc_original_align"]
        if k in raw
    ]
    compact_names = identity + [
        "dino_patch_center",
        "dino_center",
        "ssim_center_128",
        "mae_center_128",
        "gradient_diff_center_128",
        "contrast_center_128",
        "neg_alignment_displacement",
    ]
    compact = np.stack([raw[k] for k in compact_names], -1)
    names = np.unique(d["models"])
    gen = (d["models"][..., None] == names).astype(float)
    gen = gen[:, 0] - gen[:, 1]
    out = {
        "identity": np.stack([raw[k] for k in identity], -1),
        "compact": compact,
        "full": delta,
        "generator": gen,
        "combo": np.column_stack((compact, gen)),
        "all": np.column_stack((delta, gen)),
    }
    return raw, out


def ridge(x, y, test, penalty=10):
    scale = np.sqrt((x * x).mean(axis=0)).clip(1e-5)
    train = x / scale
    w = np.linalg.solve(
        train.T @ train + penalty * np.eye(x.shape[-1]), train.T @ (y - 0.5)
    )
    return np.clip(0.5 + (test / scale) @ w, 0, 1)


def predict(x, y, test, name):
    if name.startswith("boost"):
        model = HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=7,
            min_samples_leaf=30,
            l2_regularization=10,
            early_stopping=False,
            random_state=1385,
        )
        model.fit(np.r_[x, -x], np.r_[y, 1 - y])
        return np.clip(0.5 + 0.5 * (model.predict(test) - model.predict(-test)), 0, 1)
    return ridge(x, y, test)


def priors(d):
    _raw, sets = features(d)
    sets["boost_all"] = sets["all"]
    sets["boost_compact"] = sets["compact"]
    sets["boost_combo"] = sets["combo"]
    return sets


def crossfit(d, train):
    y = fraction(d)
    f = split(d)
    results = {}
    for name, x in priors(d).items():
        p = np.zeros_like(y)
        for fold in range(5):
            test = train & (f == fold)
            fit = train & ~test
            p[test] = predict(x[fit], y[fit], x[test], name)
        if (~train).any():
            p[~train] = predict(x[train], y[train], x[~train], name)
        results[name] = p
    return results


def exact_panel(d, k):
    n = d["counts"].sum(1)[:, None]
    a = d["counts"][:, 0, None]
    j = np.arange(k + 1)
    prob = hypergeom.pmf(j, n, a, k)
    assert np.allclose(prob.sum(1), 1) and n.min() > k
    return prob, j / k, (a - j) / (n - k)


def evaluate(pred, y, prob):
    acc = prediction_accuracy(y, pred)
    brier = (pred - y) ** 2 + y * (1 - y)
    return np.sum(acc * prob, 1), np.sum(brier * prob, 1)


def stats(values, groups, weights=None):
    if weights is None:
        weights = np.ones(len(values))
    names, index = np.unique(groups, return_inverse=True)
    tally = np.bincount(index, weights=values * weights)
    count = np.bincount(index, weights=weights)
    ids = np.random.default_rng(6381).integers(len(names), size=(10000, len(names)))
    denom = count[ids].sum(1)
    bs = tally[ids].sum(1)[denom > 0] / denom[denom > 0]
    return [float(tally.sum() / count.sum()), *np.quantile(bs, [0.025, 0.975]).tolist()]


def panel(d, prior, k, train, test):
    prob, observed, y = exact_panel(d, k)
    p = prior[:, None]
    delta = observed - p
    w = np.sum((prob * (y - p) * delta)[train]) / np.sum((prob * delta**2)[train])
    w = np.clip(w, 0, 1)
    scores = {}
    out = {"weight": float(w)}
    for name, pred in [("prior", p), ("panel", observed), ("updated", p + w * delta)]:
        a, b = evaluate(pred, y, prob)
        scores[name] = (a[test], b[test])
        out[name] = {"agreement": float(a[test].mean()), "brier": float(b[test].mean())}
    a, b = scores["prior"]
    c, e = scores["updated"]
    ids = d["photos"][test]
    out["agreement_gain"] = stats(c - a, ids)
    out["brier_reduction"] = stats(b - e, ids)
    return out


def consensus(d, rules, k, test):
    n = d["counts"].sum(1)
    a = d["counts"][:, 0]
    use = test & (n > k)
    A = hypergeom.pmf(k, n[use], a[use], k)
    B = hypergeom.pmf(0, n[use], a[use], k)
    weights = A + B
    target = A / np.maximum(weights, 1e-30)
    human = (
        (A * (a[use] - k) + B * (n[use] - a[use] - k))
        / (n[use] - k)
        / np.maximum(weights, 1e-30)
    )
    out = {
        "n": int(use.sum()),
        "accept": float(weights.mean()),
        "human": stats(human, d["photos"][use], weights),
    }
    for name, pred in rules.items():
        acc = prediction_accuracy(target, pred[use])
        out[name] = {
            "accuracy": float(np.average(acc, weights=weights)),
            "minus_human": stats(acc - human, d["photos"][use], weights),
        }
    return out


def choose(d, train, test):
    y = fraction(d)
    raw, _sets = features(d)
    rules = {
        k: 0.5 + 0.5 * np.sign(raw[k])
        for k in ["dino_patch_center", "dino_patch", "sface", "arc", "mae_center_128"]
        if k in raw
    }
    signals = np.stack(
        [raw[k] for k in ["dino_patch_center", "sface", "arc"] if k in raw], 1
    )
    blend = (signals / signals[train].std(0)).mean(1)
    rules["blend"] = 0.5 + 0.5 * np.sign(blend)
    rules["blend_two"] = 0.5 + 0.5 * np.sign(
        (signals[:, :2] / signals[train, :2].std(0)).sum(1)
    )
    scores = {
        k: float(prediction_accuracy(y[train], p[train]).mean())
        for k, p in rules.items()
    }
    teacher = max(scores, key=scores.get)
    c = crossfit(d, train)
    candidates = {
        k: (
            float(prediction_accuracy(y[train], p[train]).mean()),
            float(((p[train] - y[train]) ** 2).mean()),
        )
        for k, p in c.items()
    }
    best = min(candidates, key=lambda k: candidates[k][1])
    prior = c[best]
    p = {k: v for k, v in rules.items()}
    p["prior"] = prior
    report = {
        "train_pairs": int(train.sum()),
        "test_pairs": int(test.sum()),
        "heldout_photos": len(np.unique(d["photos"][test])),
        "teacher": teacher,
        "best": best,
        "prior_candidates": candidates,
    }
    report["accuracy"] = {
        k: float(prediction_accuracy(y[test], v[test]).mean()) for k, v in p.items()
    }
    report["update"] = {str(k): panel(d, prior, k, train, test) for k in (1, 3)}
    report["consensus"] = {str(k): consensus(d, p, k, test) for k in (3, 5, 8)}
    return report, prior, rules[teacher]
