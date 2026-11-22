"""Exact one-review estimate, excluding that person from outcome ratings."""

import sys

import numpy as np

from people import save, split
from study import features, forecasts, lower


def compute():
    group, _, rate, answer, num = split()
    pred = forecasts(features())
    rng = np.random.default_rng(1632)
    weights = np.ones((5001, len(group)))
    for g in np.unique(group):
        mask = group == g
        n = mask.sum()
        weights[1:, mask] = rng.multinomial(n, np.full(n, 1 / n), 5000)
    scores = {
        name: np.zeros(len(weights)) for name in [*pred, "human", "numeric", "random"]
    }
    solved = {name: v.copy() for name, v in scores.items()}
    for e in range(3):
        for pos in [0, 1]:
            levels = np.array([pos - 1, pos])
            yy = answer[:, e] == 0
            origin = rate[:, e]
            counts = weights @ (origin[:, None] == levels)
            total = weights @ ((origin[:, None] == levels) & yy[:, None])
            freq = total / counts
            for method in [*pred, "random"]:
                a, b = pred[method][e, pos : pos + 2] if method != "random" else (0, 0)
                chance = lower(a, b)
                scores[method] += (chance * freq[:, 0] + (1 - chance) * freq[:, 1]) / 6
                solved[method] += (chance if pos else 1 - chance) / 6
            for method, values in [("human", answer[:, e]), ("numeric", num[:, e])]:
                for k, r in enumerate(levels):
                    observed = (origin == r) & np.isfinite(values)
                    # Relative rate of alternatives known. Infer apparent
                    # speeds from the observed response, then minimize |log|.
                    xs = values[observed] - k
                    prob = lower(xs, xs + 1)
                    repeat = weights[:, observed]
                    eligible = repeat / repeat.sum(1, keepdims=True)
                    own = (total[:, k, None] - repeat * yy[observed]) / (
                        counts[:, k, None] - repeat
                    )
                    switched = freq[:, 1 - k, None]
                    same = prob if k == 0 else 1 - prob
                    scores[method] += (
                        np.sum(eligible * (same * own + (1 - same) * switched), axis=1)
                        / 12
                    )
                    solved[method] += (eligible @ (prob if pos else 1 - prob)) / 12

    def ci(v):
        return {
            "point": float(v[0]),
            "ci95": np.quantile(v[1:], [0.025, 0.975]).tolist(),
        }

    def summary(state):
        return {
            "means": {k: ci(x) for k, x in state.items()},
            "human_minus": {
                k: ci(state["human"] - x) for k, x in state.items() if k != "human"
            },
        }

    acc = {
        k: int(
            sum(
                np.count_nonzero(
                    np.clip(np.rint(v[e, rate[:, e] + 1]), -1, 1) == rate[:, e]
                )
                for e in range(3)
            )
        )
        for k, v in pred.items()
    }
    acc["human"] = int((rate == answer).sum())
    return {
        "normal_rate": summary(scores),
        "original_rate": summary(solved),
        "correct_of_531": acc,
    }


if __name__ == "__main__":
    out = compute()
    print(out["normal_rate"]["means"])
    print(out["correct_of_531"])
    save("direct.json", out, "--check" in sys.argv)
