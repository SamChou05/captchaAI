"""Which native beat track or metrical variant best predicts a new listener?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from prepare import TAKES

N = 198


def user_roles(d):
    rng = np.random.default_rng(11475)
    panels = d["panels"]
    group = np.empty(len(panels), int)
    for c in np.unique(panels):
        idx = rng.permutation(np.flatnonzero(panels == c))
        group[idx] = (np.arange(len(idx)) + rng.integers(3)) % 3
    return group


def grouped_sum(song, x):
    out = np.zeros((N, x.shape[1]))
    np.add.at(out, song, x)
    n = np.bincount(song, minlength=N)
    assert n.min() >= 2
    return out, n[:, None]


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def automatic(x, y, fold, test):
    # Outside the test fold, create inner held-out predictions for calibration.
    z = np.zeros_like(y)
    for other in np.unique(fold):
        train = (fold != test) & (fold != other)
        sel = fold == other
        model = HistGradientBoostingRegressor(
            max_iter=60,
            max_leaf_nodes=7,
            l2_regularization=2,
            min_samples_leaf=10,
            learning_rate=0.08,
            early_stopping=False,
            random_state=132,
        )
        model.fit(x[train].reshape(-1, x.shape[-1]), centered(y)[train].ravel())
        z[sel] = model.predict(x[sel].reshape(-1, x.shape[-1])).reshape(sel.sum(), -1)
    return z


def fit_predict(x, train, test, y, w):
    tx = centered(x[train])
    size = tx.shape[-1]
    xt = tx.reshape(-1, size)
    weighted = (tx * w[train, None, None]).reshape(-1, size)
    rhs = weighted.T @ centered(y[train]).reshape(-1, y.shape[-1])
    beta = np.linalg.solve(weighted.T @ xt + np.eye(size) * 0.25, rhs)
    return x[test] @ beta


def evaluate(d, num):
    f = np.zeros(N, dtype=int)
    for k, (_, te) in enumerate(GroupKFold(5).split(f, groups=d["source"])):
        f[te] = k
    song = d["song"]
    u = d["utility"][:, :num]
    cols = d["features"][:, :num]
    assert np.isfinite(cols).all()
    person = user_roles(d)[d["person"]]
    events = len(u)
    target = np.full((events, num, 2), np.nan)
    picks = defaultdict(lambda: np.full((events, 2), -1, dtype=int))
    for v in range(3):
        fit = person == v
        supply = person == (v + 1) % 3
        evaluate = person == (v + 2) % 3
        assert not (fit & supply | fit & evaluate | supply & evaluate).any()
        total, n = grouped_sum(song[fit], u[fit])
        pool = total / n
        # Among training subjects, exclude the current prefix supplier's score.
        leaveout = (total[song] - u) / (n[song] - 1)
        y = np.stack([leaveout, u], axis=-1)
        total_eval, n_eval = grouped_sum(song[evaluate], u[evaluate])
        truth = (total_eval / n_eval)[song]
        target[supply] = np.stack([truth[supply], u[supply]], axis=-1)
        for outer in range(5):
            auto = automatic(cols, pool, f, outer)[song]
            tr = fit & (f[song] != outer)
            te = supply & (f[song] == outer)
            pred = auto[te].argmax(1)[:, None]
            picks["auto"][te] = pred
            for j, name in enumerate(TAKES):
                age = d["elapsed"][:, j]
                deadline = (
                    5 if name.startswith("warm") else 30 if name == "full" else 15
                )
                sig = d["signals"][:, j, :num]
                tx = np.concatenate([auto[:, :, None], sig], axis=-1)
                z = fit_predict(tx, tr & (age < deadline), te, y, 1 / n[song, 0])
                selected = z.argmax(1)
                # Fixed tap heuristic ranks phase and interval agreement.
                direct = (sig[te, :, 0] + sig[te, :, 2]).argmax(1)[:, None]
                for lim in (
                    [3, 5, 15]
                    if name.startswith("cold")
                    else [3, 5]
                    if name.startswith("warm")
                    else [deadline]
                ):
                    tag = name + (
                        "/" + str(lim) if name[:-1] in ("cold", "warm") else ""
                    )
                    picks[tag][te] = np.where(age[te, None] < lim, selected, pred)
                    if lim == 3 or name in ("first15", "full"):
                        picks["tap_heuristic_" + tag][te] = np.where(
                            age[te, None] < lim, direct, pred
                        )
    for start in ["cold", "warm"]:
        best = picks[start + "1/3"].copy()
        for k in [2, 4]:
            name = start + str(k)
            got = d["elapsed"][:, TAKES.index(name)] < 3
            best[got] = picks[name + "/3"][got]
        picks[start + "_available_3s"] = best
    assert np.isfinite(target).all()
    picks["madmom"] = np.zeros((events, 2), int)
    picks["beat_this"] = np.ones((events, 2), int)
    picks["hindsight"] = target.argmax(1)
    scores = {}
    for key, p in picks.items():
        assert p.min() >= 0
        vals = target[np.arange(events)[:, None], p, np.arange(2)]
        total, n = grouped_sum(song, vals)
        scores[key] = total / n
    return scores, f


def main(path, output, num):
    d = dict(np.load(path))
    vals, fold = evaluate(d, num)
    np.savez_compressed(
        output / f"scores{num}.npz",
        stem=d["stem"],
        country=d["source"],
        fold=fold,
        periods=d["periods"],
        agreement=d["disagreement"],
        **vals,
    )
    for key in [
        "madmom",
        "beat_this",
        "auto",
        "cold1/3",
        "cold2/3",
        "cold4/3",
        "cold4/5",
        "warm4/3",
        "first15",
        "full",
        "hindsight",
    ]:
        print(key, vals[key].mean(0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("num", choices=(2, 10), type=int)
    ap.add_argument("--data", type=Path, default=Path("data.npz"))
    ap.add_argument("--out", type=Path, default=Path("."))
    arg = ap.parse_args()
    main(arg.data, arg.out, arg.num)
