"""Leave both candidate artworks out. Learn a ranking rule with optional k repeat outcomes per candidate."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom, spearmanr


def measure(data, y, counts, k, gallery):
    eligible = np.isfinite(y) & (counts[:, 0] >= k)
    y = y[eligible]
    c = counts[eligible]
    n, h = c[:, 0], c[:, 1]
    u = h / n
    v = u * (1 - u) * (n - k) / (k * np.maximum(n - 1, 1))
    bins = np.arange(k + 1)
    freq = bins / k
    prob = hypergeom.pmf(bins[None, :], n[:, None], h[:, None], k)
    assert np.allclose(prob.sum(1), 1)
    s = data["percept"][eligible]
    # Standardization uses model outputs only. A constant kernel approximates an unpenalized intercept.
    f = [(s - s.mean()) / s.std()]
    if gallery:
        res = data["resmem"][eligible]
        f.append((res - res.mean()) / res.std())
    kernel = data["kernel"][eligible][:, eligible] + np.array(f).T @ np.array(f) + 100
    ix = np.arange(len(y))
    inv = np.linalg.inv(kernel + 2 * np.eye(len(y)))
    # Put both candidates in the test fold; enumerate all pairs from the same submission brief.
    # The two-column projection of the inverse implements leaving two rows out of a kernel ridge fit.
    a, b = np.triu_indices(len(y), 1)
    brief = data["contest"][eligible]
    keep = brief[a] == brief[b]
    a, b = a[keep], b[keep]
    test = np.stack((a, b), 1)
    block = inv[test[:, :, None], test[:, None, :]]
    coef_y = inv @ y
    coef_u = inv @ u
    hold_y = np.linalg.solve(block, coef_y[test, None])[:, :, 0]
    hold_u = np.linalg.solve(block, coef_u[test, None])[:, :, 0]
    pred = y[test] - hold_y
    expected = u[test] - hold_u
    # Fit an extra nonnegative coefficient for k actual binary responses by expected squared loss.
    # On the training items this averages out every random k-subset without replacement.
    cov = u @ coef_y - (coef_u[test] * hold_y).sum(1)
    residual = u @ coef_u - (coef_u[test] * hold_u).sum(1)
    gamma = np.clip(cov / (residual + (v.sum() - v[test].sum(1)) / 2 + 1e-10), 0, 1)
    # Sanity-check the leave-pair-out computation against direct fitting on a subset.
    for z in [0, len(a) // 2, len(a) - 1]:
        train = np.setdiff1d(ix, test[z])
        train_inv = np.linalg.inv(kernel[np.ix_(train, train)] + 2 * np.eye(len(train)))
        direct = kernel[np.ix_(test[z], train)] @ train_inv
        assert np.allclose(pred[z], direct @ y[train])
        assert np.allclose(expected[z], direct @ u[train])
        assert np.isclose(cov[z], u[train] @ train_inv @ y[train])
    post = pred[:, :, None] + gamma[:, None, None] * (freq - expected[:, :, None])
    old = np.sign(pred[:, 0] - pred[:, 1])
    pr = prob[a, :, None] * prob[b, None, :]
    updated = (np.sign(post[:, 0, :, None] - post[:, 1, None, :]) * pr).sum((1, 2))
    human = (np.sign(freq[:, None] - freq[None, :]) * pr).sum((1, 2))
    midpoint = y[test].mean(1)
    delta = (y[a] - y[b]) / 2
    improvement = delta * (updated - old)
    se = ((np.clip(post, 0, 1) - y[test, None]) ** 2 * prob[test]).sum(2) - (
        np.clip(pred, 0, 1) - y[test]
    ) ** 2
    boot = np.random.default_rng(789).multinomial(
        len(y), np.ones(len(y)) / len(y), size=2000
    )
    wt = boot[:, a] * boot[:, b]

    def interval(v):
        return [v.mean(), *np.quantile(wt @ v / wt.sum(1), [0.025, 0.975])]

    return {
        "works": len(y),
        "pairs": len(a),
        "probe_rate": u.mean(),
        "rho_probe": float(spearmanr(u, y).statistic),
        "rho_pc": float(spearmanr(s, y).statistic),
        "gain": interval(improvement),
        "mse_change": interval(se.mean(1)),
        "gain_vs_frozen": interval(delta * (updated - np.sign(s[a] - s[b]))),
        "gamma": gamma.mean(),
        "random": midpoint.mean(),
        "percept": (midpoint + delta * np.sign(s[a] - s[b])).mean(),
        "auto": (midpoint + delta * old).mean(),
        "updated": (midpoint + delta * updated).mean(),
        "human_only": (midpoint + delta * human).mean(),
    }


def run(data, typ):
    c = data[typ]
    long = c[:, 13:].sum(1)
    rates = long[:, 1] / long[:, 0]
    out = {}
    for label, target in [("online", rates), ("gallery", data["gallery"])]:
        res = {}
        for lag, start, end in [
            ("adjacent", 1, 2),
            ("short", 2, 4),
            ("medium", 4, 8),
            ("pooled", 1, 8),
            ("delayed", 13, 20),
        ]:
            if label == "online" and lag == "delayed":
                continue
            for k in [1, 3, 10]:
                if k == 10 and lag in ["adjacent", "short"]:
                    continue
                key = f"{lag}_{k}"
                res[key] = measure(
                    data, target, c[:, start:end].sum(1), k, label == "gallery"
                )
        out[label] = res
    return out


if __name__ == "__main__":
    data = dict(np.load("artwork.npz"))
    results = {typ: run(data, typ) for typ in ["counts", "inclusive"]}
    Path("art_results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
