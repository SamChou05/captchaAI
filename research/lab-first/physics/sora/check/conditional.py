"""Fit a second estimator directly to the selected screen and response outcomes."""

import numpy as np

from episodes import episodes
from priors import POS, RATING, boot, interval, load, write


def moments(c, k):
    a, b, r, w = episodes(c, k)
    n = int(c.sum())
    a = a / 10
    b = b / k
    high = a @ POS >= 0.8 - 1.0e-9
    low = a @ POS <= 0.2 + 1.0e-9
    z = b @ POS
    qualifies = high | low
    passed = (high & (z == 1)) | (low & (z == 0))
    # In the passing subset z=key, hence binary carries no additional information.
    fine = np.column_stack(
        [b[:, 0] - (1 - z) / 3, b[:, 1] - (1 - z) / 3, b[:, 4] - z / 2]
    )
    x = np.column_stack(
        [np.ones(len(a)), a[:, [0, 1, 3, 4]], high, z - high, fine, r @ RATING, r @ POS]
    )
    factor = (3 - k) / ((n - 13) * (n - 10 - k - 1))
    stats = {}
    for label, take in [
        ("all", np.ones(len(a), bool)),
        ("screen", qualifies),
        ("pass", passed),
    ]:
        ww = w * take
        mat = x.T @ (ww[:, None] * x)
        mat[-2, -2] += ww @ ((r @ (RATING**2) - (r @ RATING) ** 2) * factor)
        mat[-1, -1] = ww @ (r @ POS)
        stats[label] = mat
    return stats


def score(d, mats, w):
    n, k = d["ratings"].shape
    m = mats.shape[1]
    # Constant -> per-item predictors, other columns retained.
    transform = np.zeros((n, m, k + m))
    transform[:, 0, 0] = 1
    transform[:, 0, 1 : 1 + k] = d["ratings"]
    transform[:, 1:, 1 + k :] = np.eye(m - 1)
    z = transform.transpose(0, 2, 1) @ mats @ transform
    res = {}
    for name, j in [("baseline", k + 6), ("binary", k + 7), ("full", k + 10)]:
        loss = np.zeros((n, 2))
        for f in range(5):
            test = d["folds"] == f
            source = z[~test].sum(0)
            x = source[:j, :j]
            penalty = 0.1 * np.maximum(np.diag(x) - x[0] * x[0] / x[0, 0], 1e-6)
            penalty[0] = 0
            coef = np.linalg.solve(x + np.diag(penalty), source[:j, -2:])
            vec = np.zeros((m + k, 2))
            vec[:j] = coef
            vec[-2:] = -np.eye(2)
            loss[test] = np.einsum("ij,nim,mj->nj", vec, z[test], vec)
        vals = w @ loss / (w @ mats[:, 0, 0])[:, None]
        vals[:, 0] = np.sqrt(vals[:, 0])
        res[name] = vals
    out = {k: v[0].tolist() for k, v in res.items()}
    for base in ("baseline", "binary"):
        x = res[base] - res["full"]
        out["gain_vs_" + base] = [interval(x[:, i]) for i in (0, 1)]
    return out


def main():
    d = load()
    w = boot(d)
    results = {}
    for k in (1, 3):
        z = [moments(c, k) for c in d["counts"]]
        results[k] = {
            label: score(d, np.stack([v[label] for v in z]), w) for label in z[0]
        }
    write("conditional.json", results)


if __name__ == "__main__":
    main()
