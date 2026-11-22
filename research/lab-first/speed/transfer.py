"""Do natural-rate labels from other actions improve calibration on a new action?"""

import sys
from collections import defaultdict

import numpy as np

from people import save, split
from study import features, lower

DRAWS = 500


def mapping(values, train):
    # Matrix taking six training clip means to three predictions on a new event.
    a = values.reshape(9, -1)
    x = a[train]
    z = (a - x.mean(0)) / np.maximum(x.std(0), 1e-6)
    first = z[train]
    last = z[~train]
    return (
        last @ np.linalg.solve(first.T @ first + 0.05 * np.eye(a.shape[1]), first.T)
        + 1 / 6
    )


def run():
    _, fold, rate, ans, _ = split()
    feats = features()
    choice = np.arange(-1, 2)
    shapes = {
        "model": ["raw"],
        "flow": ["flow"],
        "duration": ["duration"],
        "combined": ["raw", "flow", "duration"],
    }
    results = {}
    rng = np.random.default_rng(419)
    for n in [1, 3, 8, "all"]:
        totals = defaultdict(list)
        for i in range(5):
            tr = fold != i
            for e in range(3):
                known = np.repeat(np.arange(3) != e, 3)
                obs = []
                for j in range(3):
                    if j == e:
                        continue
                    for k in choice:
                        group = ans[tr & (rate[:, j] == k), j]
                        if n == "all":
                            mean = np.full(DRAWS, group.mean())
                        else:
                            idx = np.argsort(rng.random((DRAWS, len(group))), axis=1)[
                                :, :n
                            ]
                            mean = group[idx].mean(1)
                        obs.append(mean)
                actual = np.tile(choice, 2)
                outputs = np.stack(obs, axis=-1)
                target = np.array(
                    [(ans[~tr & (rate[:, e] == k), e] == 0).mean() for k in choice]
                )
                for name, keys in shapes.items():
                    x = np.stack([feats[z] for z in keys], axis=-1)
                    mapper = mapping(x, known)
                    for t, y in [
                        ("human", outputs),
                        ("metadata", actual[None, :]),
                        ("estimator", feats["raw"].ravel()[known][None, :]),
                    ]:
                        p = y @ mapper.T
                        keep = lower(p[:, :-1], p[:, 1:]).mean(axis=0)
                        val = np.mean(target[:-1] * keep + target[1:] * (1 - keep))
                        totals[name + "_" + t].append(val)
        results[str(n)] = {k: float(np.mean(v)) for k, v in totals.items()}
    return results


if __name__ == "__main__":
    s = run()
    save("transfer.json", s, "--check" in sys.argv)
    print(s["8"])
