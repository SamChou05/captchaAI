"""Exploratory value of the fifth response given four previously unanimous votes."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from analyze import classify, generalist, loss
from followup import train


def main():
    models = train(Path("."))
    rows = json.load(open("followup/roster.json"))
    ix = [i for i, r in enumerate(rows) if r["arm"] == "fast"]
    votes = np.load("followup/judgments.npz")["votes"][ix]
    assert (votes[:, 0, None] == votes[:, :4]).all()
    key = np.eye(3)[votes[:, 0]]
    fifth = np.eye(3)[votes[:, 4]]
    target = {"four": key, "human": (4 * key + fifth) / 5, "fifth_alone": fifth}
    raw = np.load("followup/kernels.npz")["levels"][ix].astype(float)
    preds = {
        k: (raw @ models[k].T).argmax(axis=1)[:, 0]
        for k in ["aligned", "dino", "ensemble"]
    }
    preds.update({k: v[ix] for k, v in generalist(rows, Path("followup")).items()})
    for k, v in preds.items():
        target["four_plus_" + k] = (4 * key + np.eye(3)[v]) / 5
    x = raw - raw.mean(axis=1, keepdims=True)
    scale = x.std(axis=(0, 1))
    x = x / scale
    channels = list(np.load("kernels.npz")["channels"])
    prior = np.array([0.5 if k in ("aligned", "dino") else 0 for k in channels])
    w = {"frozen_ensemble": models["ensemble"]}

    def learn(y):
        res = minimize(
            loss,
            prior,
            args=(x, y, prior),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * len(prior),
        )
        assert res.success
        return res.x / scale

    for k, y in target.items():
        w[k] = learn(y)[None, :]
    rng = np.random.default_rng(805)
    dissent = (votes[:, 4] != votes[:, 0]).sum()
    alternatives = []
    for _ in range(100):
        vote = votes[:, 0].copy()
        changed = rng.choice(len(votes), dissent, replace=False)
        vote[changed] = (vote[changed] + rng.integers(1, 3, dissent)) % 3
        alternatives.append(learn((4 * key + np.eye(3)[vote]) / 5))
    w["four_plus_random_dissent"] = np.stack(alternatives)
    ood = np.load("kernels.npz")["rendition"].astype(np.float32)
    print(json.dumps(classify(ood, w, False), indent=2))


if __name__ == "__main__":
    main()
