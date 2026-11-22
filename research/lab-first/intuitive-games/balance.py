"""Test opening-policy transfer in the otherwise fixed Intuitive Gamer simulator."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from board import fit, folds, predict, read, weight
from history import heuristic


def main():
    d = read()
    roll = np.load("continuation.npz")
    games = d["game"]
    new = (games != 1) & (d["turn"] == 0)
    idx = np.flatnonzero(new)
    predicted = {k: v[idx][None] for k, v in d["probs"].items()}
    predicted["radial"] = heuristic(d)["radial"][idx][None]
    predicted["observed"] = np.eye(100)[d["y"][idx]][None]
    model = np.zeros((10, len(idx), 100))
    rng = np.random.default_rng(9538)
    for tr, te, _ in folds(d):
        te = te[d["turn"][te] == 0]
        tr = tr[d["turn"][tr] == 0]
        dest = np.searchsorted(idx, te)
        assert np.array_equal(idx[dest], te)
        for draw in range(10):
            old = rng.choice(tr, 128, replace=False)
            model[draw, dest] = predict(d, te, fit(d, old))
    predicted["human"] = model
    results = json.loads(Path("matches.json").read_text())
    y = np.array([r["payoff"] for r in results])[d["match"][idx]]
    cond = np.stack([roll[str(i)] for i in games[idx]])
    weights = weight(d, idx)
    arms = defaultdict(dict)
    for key, policy in predicted.items():
        prob = np.einsum("dni,nic->dnc", policy, cond)
        assert np.allclose(prob.sum(axis=-1), 1)
        pred = prob[..., 2] - prob[..., 0]
        sq = (pred - y) ** 2
        brier = np.sum((prob - np.eye(3)[y + 1]) ** 2, axis=-1)
        for metric, v in [("payoff_mse", sq), ("outcome_brier", brier)]:
            arms[metric][key] = weights @ v.mean(0)
        error = np.zeros(len(weights))
        for game in np.unique(games[idx]):
            use = games[idx] == game
            err = weights[:, use] @ (pred[:, use] - y[use]).T
            error += abs(err).mean(1)
        arms["design_payoff_mae"][key] = error
    output = {}
    center = d["probs"]["center"][idx]
    region = center == center.max(1, keepdims=True)
    output["center_probability"] = {
        k: float(weights[0] @ (p * region[None]).sum(axis=-1).mean(0))
        for k, p in predicted.items()
    }
    for metric, v in arms.items():
        z = {}
        for who in ["human", "observed"]:
            z[who] = {}
            for k, u in v.items():
                diff = v[who] - u
                z[who][k] = (
                    np.array([diff[0], *np.quantile(diff[1:], [0.025, 0.975])])
                    .round(6)
                    .tolist()
                )
        output[metric] = {
            "scores": {k: float(u[0]) for k, u in v.items()},
            "differences": z,
        }
    Path("balance.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
