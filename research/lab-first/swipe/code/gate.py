"""Post-hoc test of collecting only swipes the existing decoder reads correctly."""

import sys

import numpy as np

from calibrate import data, fit, indices, reference, score
from synth import OUT


def run(layout, w):
    x, y = data(layout, "human")
    test = data(layout, "test")
    ok = score((x, y), w)[:, 0]
    accepted = np.flatnonzero(ok)
    rng = np.random.default_rng(5258)
    pred = {k: [] for k in ("accepted", "cost_matched", "random_retained_count")}
    for pick in indices():
        retained = pick[ok[pick]]
        choices = {
            "accepted": rng.choice(accepted, 64, replace=False),
            "cost_matched": retained,
            "random_retained_count": rng.choice(pick, len(retained), replace=False),
        }
        for name, which in choices.items():
            fitted = fit(x[which], y[which], w)
            pred[name].append(score(test, fitted))
    np.savez_compressed(OUT / f"{layout}_gate.npz", **pred)


if __name__ == "__main__":
    w = reference()
    for layout in sys.argv[1:] or (
        "german",
        "azerty",
        "spanish",
        "russian",
        "russian_full",
    ):
        run(layout, w)
