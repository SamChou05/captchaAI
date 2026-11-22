"""Sensitivity of one-review ranking to unknown single-voter disagreement."""

import numpy as np
from models import column, numeric, review, textmatrix
from run import write
from scipy.sparse import hstack
from sklearn.linear_model import Ridge
from source import load, pairs


def main():
    rows = [r for r in load()[1] if r["strict"]]
    n = len(rows)
    profiles = review(rows, "one")
    response = (profiles @ np.array([1, 2])).astype(int)
    fold = column(rows, "fold")
    pc = column(rows, "pc")
    _, meta = numeric(rows)
    ids = np.repeat(np.arange(n), 3)
    coding = np.tile(np.eye(3)[:, 1:], (n, 1))
    potential = np.empty((n, 3))
    for f in range(5):
        tr = fold != f
        x = textmatrix(rows, tr, meta)[ids]
        ix = tr[ids]
        a = hstack([x, profiles.reshape(-1, 2)], format="csr")
        b = hstack([x, coding], format="csr")
        fit = Ridge(alpha=9, solver="lsqr", tol=1e-7).fit(a[ix], pc[ids][ix])
        potential[~tr] = fit.predict(b[~ix]).reshape(-1, 3)
    core = np.load("predictions.npz")
    np.testing.assert_allclose(
        np.take_along_axis(potential, response, axis=1), core["text_one"]
    )
    a, b = pairs(rows, order=True)
    # For each ordered pair, only the first candidate is reviewed.
    margins = (potential[a] - core["text"][b]) * np.sign(pc[a] - pc[b])[:, None]
    credit = (margins > 1e-9) + 0.5 * (np.abs(margins) <= 1e-9)
    value = np.zeros((n, 3))
    np.add.at(value, a, credit)
    # Votes are shared across pairs. Optimize *after* summing pair contributions.
    original = np.take_along_axis(value, response, axis=1)
    denom = 3 * len(a)
    exact = original.sum() / denom
    worst = (2 * original + value.min(1)[:, None]).sum() / (3 * denom)
    best = (2 * original + value.max(1)[:, None]).sum() / (3 * denom)
    alternative = (value.sum(1)[:, None] - original).sum() / (2 * denom)
    base = (
        0.5
        + 0.5
        * np.sign((core["text"][a] - core["text"][b]) * np.sign(pc[a] - pc[b])[:, None])
    ).mean()
    write(
        "individual.json",
        dict(
            automatic=base,
            consensus=exact,
            strict_majority_min=worst,
            strict_majority_max=best,
            uniform_noise_break_even=(base - alternative) / (exact - alternative),
            uniform_noise={
                str(q): exact * q + alternative * (1 - q)
                for q in (2 / 3, 0.8, 0.9, 1.0)
            },
        ),
    )


if __name__ == "__main__":
    main()
