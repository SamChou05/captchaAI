"""Value of one BAPPS vote on the same item, integrated over distinct ordered votes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

KINDS = ["lpips_alex", "lpips_vgg", "dists", "milo", "pixel"]


def pack():
    d = {
        "item": np.load("id.npy"),
        "n1": np.rint(5 * np.load("judge.npy")).astype(np.int8),
        "n": np.full(len(np.load("id.npy")), 5, np.int8),
        "overlap": np.load("overlap.npy"),
    }
    assert np.allclose(d["n1"] / 5, np.load("judge.npy"))
    d["same"] = (np.load("p0.npy") == np.load("p1.npy")).all((1, 2, 3))
    if Path("mapped.npy").exists():
        d["photo_y_x"] = np.load("mapped.npy")
    for n in KINDS:
        path = Path("gpu") / (n + ".npy")
        d[n] = np.load(path if path.exists() else n + ".npy")
    np.savez_compressed("records.npz", **d)


def features(d):
    # Orient as positive if Alex prefers the candidate. Ignore slot as a feature.
    # On exact Alex ties keep candidate 1 positive.
    orient = np.where(d["lpips_alex"][:, 0, 0] < d["lpips_alex"][:, 1, 0], -1, 1)
    scores = np.concatenate([d[k] for k in KINDS], axis=2)
    diff = orient[:, None] * (scores[:, 0] - scores[:, 1])
    scale = np.abs(scores).sum(1)
    x = np.concatenate([diff, diff / (scale + 1e-8), scale], axis=1)
    return orient, x


def labels(k):
    h = np.arange(2)
    # For first vote h, count occurrences; for second vote, exclude the first.
    weights = np.stack([5 - k, k], axis=1) / 5
    other = np.clip((k[:, None] - h) / 4, 0, 1)
    assert np.allclose((weights * other).sum(1), k / 5)
    return weights, other


def calibrate(scores, k, train, helped):
    n = len(scores)
    z = np.repeat(
        np.column_stack((np.ones(n), logit(np.clip(scores, 0.015, 0.985))))[:, None, :],
        2,
        axis=1,
    )
    if helped:
        z = np.concatenate([z, np.broadcast_to([-1, 1], (n, 2))[:, :, None]], axis=2)
    w, y = labels(k)
    a = z[train].reshape(-1, z.shape[-1])
    b = y[train].reshape(-1)
    wt = w[train].reshape(-1)

    def loss(par):
        l = a @ par
        return wt @ (np.logaddexp(0, l) - l * b), a.T @ (wt * (expit(l) - b))

    result = minimize(loss, np.zeros(z.shape[-1]), jac=True, method="L-BFGS-B")
    assert result.success, result.message
    return expit(z @ result.x)


def hgb():
    return HistGradientBoostingRegressor(
        max_iter=120,
        max_leaf_nodes=7,
        min_samples_leaf=60,
        l2_regularization=1,
        learning_rate=0.08,
        early_stopping=False,
        max_bins=64,
        random_state=213,
    )


def fit(x, k, fold):
    n = len(k)
    base = np.full((n, 2), np.nan)
    plus = base.copy()
    for f in range(5):
        cal = fold == (f + 1) % 5
        test = fold == f
        train = ~(cal | test)
        fit = hgb().fit(x[train], k[train] / 5)
        raw = fit.predict(x)
        base[test] = calibrate(raw, k, cal, False)[test]
        plus[test] = calibrate(raw, k, cal, True)[test]
    assert np.isfinite(base + plus).all()
    return base, plus


def measure(p, k):
    w, y = labels(k)
    # Score a second, distinct binary response.
    agr = 0.5 + (y - 0.5) * np.sign(p - 0.5)
    brier = y * (1 - p) ** 2 + (1 - y) * p * p
    return (w * agr).sum(1), (w * brier).sum(1)


def interval(row, groups):
    ids, inv = np.unique(groups, return_inverse=True)
    total = np.bincount(inv, weights=row)
    size = np.bincount(inv)
    sample = []
    rng = np.random.default_rng(9124)
    for _ in range(40):
        ix = rng.integers(len(ids), size=(50, len(ids)))
        sample.extend((total[ix].sum(1) / size[ix].sum(1)).tolist())
    return np.quantile(sample, [0.025, 0.975]).tolist()


def summarize(k, groups, base, plus, sel):
    agr, brier = measure(base, k)
    pa, pb = measure(plus, k)
    sa, _ = measure(np.broadcast_to([0.0, 1.0], base.shape), k)
    weights, _ = labels(k)
    switch = (weights * (np.sign(base - 0.5) != np.sign(plus - 0.5))).sum(1)

    def val(v):
        return float(v[sel].mean())

    return {
        "count": int(sel.sum()),
        "groups": len(set(groups[sel])),
        "base_agreement": val(agr),
        "assisted_agreement": val(pa),
        "single_vote_agreement": val(sa),
        "choice_changed": val(switch),
        "gain_agreement": val(pa - agr),
        "gain_ci": interval((pa - agr)[sel], groups[sel]),
        "base_brier": val(brier),
        "assisted_brier": val(pb),
        "drop_brier": val(brier - pb),
        "drop_brier_ci": interval((brier - pb)[sel], groups[sel]),
    }


def run(mode):
    with np.load("records.npz") as d:
        orient, features_all = features(d)
        selected = np.ones(len(orient), bool)
        if mode == "photo":
            groups = d["photo_y_x"][:, 0]
            selected = groups >= 0
        else:
            groups = d["overlap"]
        groups = groups[selected]
        x = features_all[selected]
        k = np.where(orient == 1, d["n1"], 5 - d["n1"])[selected]
        same = d["same"][selected]
        raw = {}
        for name in KINDS:
            s = d[name][selected]
            raw[name] = float(
                (
                    0.5
                    + (d["n1"][selected] / 5 - 0.5) * np.sign(s[:, 0, 0] - s[:, 1, 0])
                ).mean()
            )
        item = d["item"][selected]
    fold = np.empty(len(k), int)
    for f, (_, test) in enumerate(GroupKFold(5).split(x, groups=groups)):
        fold[test] = f
    base, plus = fit(x, k, fold)
    np.savez_compressed(
        mode + "_predictions.npz",
        item=item,
        fold=fold,
        orient=orient[selected],
        base=base,
        plus=plus,
    )
    uncertain = np.zeros(len(k), bool)
    uncertain[np.argsort(np.abs(base[:, 0] - 0.5), kind="stable")[: len(k) // 4]] = True
    subsets = {
        "all": np.ones(len(k), bool),
        "lowest_margin_quarter": uncertain,
        "other_three_quarters": ~uncertain,
        "different_candidates": ~same,
    }
    report = {"grouping": mode, "raw_agreement": raw}
    report.update(
        {name: summarize(k, groups, base, plus, sel) for name, sel in subsets.items()}
    )
    Path(mode + "_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pack", "photo", "overlap"])
    mode = parser.parse_args().mode
    if mode == "pack":
        pack()
    else:
        run(mode)
