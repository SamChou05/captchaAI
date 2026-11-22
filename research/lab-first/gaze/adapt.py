"""Adapt from one actor to another with human vs instructed or predicted targets."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy.linalg import solve

from clarity import ci
from solver import descriptors, folds
from source import ROOT, load


def matrix(data, items, flat_idx, slots, n):
    y = np.full((n, 4, data.shape[-1]), -5.0)
    y[flat_idx[items], slots[items]] = data
    return y.argmax(1)


def main(reps=100):
    d = load()
    k, i, j, _ = descriptors(d)
    fold = folds(d)
    y = d["labels"]
    n = len(y)
    actor = np.array([m["Actor"] == "Y" for m in d["meta"]])
    uniform = 1 / d["mask"].sum(1)
    truth = (y[i] == j).astype(float) - uniform[i]
    keys = ["base", "pseudo", "intended", "human1", "human3"]
    rates = {m: np.zeros(n) for m in keys}
    rng = np.random.default_rng(29326)
    for which in (0, 1):
        old = np.flatnonzero(actor[i] != which)
        new = np.flatnonzero(actor[i] == which)
        source = k[np.ix_(old, old)].astype(float)
        source.flat[:: len(source) + 1] += 0.06
        between = k[np.ix_(old, new)].astype(float)
        weights = solve(source, between, assume_a="pos")
        base = truth[old] @ weights
        residual = k[np.ix_(new, new)] - between.T @ weights
        estimated = matrix(base[:, None], new, i, j, n).ravel()
        newimg = actor == which
        rates["base"][newimg] = estimated[newimg] == y[newimg]
        ck = d["click"]
        for f in range(3):
            # All prior actor images come from other object sets.
            test = fold[i[new]] == f
            tgt = (fold == f) & newimg
            eligible = np.flatnonzero(newimg & (fold != f) & (d["count"] >= 3))
            assert len(eligible) >= 32
            for draw in range(reps):
                take = rng.choice(eligible, 32, replace=False)
                sample = np.array(
                    [rng.choice(d["count"][g], 3, replace=False) for g in take]
                )
                votes = np.full((n, 3), -1)
                votes[take] = ck[take[:, None], sample]
                update = np.isin(i[new], take)
                name = i[new[update]]
                option = j[new[update]]
                assert not (update & test).any()
                assert not set(d["setups"][take]) & set(d["setups"][tgt])
                target = np.column_stack(
                    [
                        estimated[name] == option,
                        y[name] == option,
                        votes[name, 0] == option,
                        (votes[name] == option[:, None]).mean(axis=1),
                    ]
                )
                target -= uniform[name, None] + base[update, None]
                cov = residual[update][:, update].copy()
                cov.flat[:: len(cov) + 1] += 0.06
                out = base[test, None] + residual[test][:, update] @ solve(
                    cov, target, assume_a="pos"
                )
                ans = matrix(out, new[test], i, j, n)
                for a, model in enumerate(keys[1:]):
                    rates[model][tgt] += (ans[tgt, a] == y[tgt]) / reps
    out = {
        name: {
            "solve": v.mean(),
            "delta_vs_base": ci((v - rates["base"]) * 100, d["setups"]),
            "delta_vs_pseudo": ci((v - rates["pseudo"]) * 100, d["setups"]),
            "delta_vs_intended": ci((v - rates["intended"]) * 100, d["setups"]),
        }
        for name, v in rates.items()
    }
    (ROOT / "adapt.json").write_text(json.dumps(out, indent=2))
    print(ROOT / "adapt.json")


if __name__ == "__main__":
    main()
