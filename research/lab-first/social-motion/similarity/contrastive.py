"""Exploratory embedding adaptation with a triplet cross-entropy objective."""

import json
from pathlib import Path

import numpy as np
import torch

from learn import SCORES, basis, getdata, knn_error, labels, matrices
from report import bootstrap, gains


def embed(sim, train):
    # Center Gram matrix around the training-item mean, then retain 48 directions.
    kernel = (
        sim
        - sim[train, :].mean(0)
        - sim[:, train].mean(1)[:, None]
        + sim[np.ix_(train, train)].mean()
    )
    w, v = np.linalg.eigh(kernel[np.ix_(train, train)])
    ids = np.flatnonzero(w > 1e-6)[-48:]
    x = kernel[:, train] @ (v[:, ids] / np.sqrt(w[ids]))
    return torch.nn.functional.normalize(torch.tensor(x, dtype=torch.float32))


def fit(x, idx, y):
    init = torch.eye(x.shape[-1])
    proj = torch.nn.Parameter(init.clone())
    opt = torch.optim.Adam([proj], lr=0.01)
    m = torch.as_tensor(y, dtype=torch.long)
    for _ in range(80):
        v = torch.nn.functional.normalize(x @ proj)
        similarity = v @ v.T
        logits = similarity[idx] / 0.25
        loss = torch.nn.functional.cross_entropy(logits, m) + 0.1 * (
            proj - init
        ).square().sum() / len(init)
        opt.zero_grad()
        loss.backward()
        opt.step()
    v = torch.nn.functional.normalize(x @ proj).detach().numpy()
    return v @ v.T


def compare(scores):
    d = {}
    for variant in ["pose", "ensemble"]:
        v = scores[variant + "_people"]
        for name in ["base", "auto", "ensemble", "human"]:
            d[variant + "_people_minus_" + name] = v - scores[variant + "_" + name]
    return d


def main():
    torch.set_num_threads(2)
    _rows, trials, raw, tr, te, truth = getdata()
    sim, _, _ = basis(raw, tr)
    ix = matrices(trials["train"])
    tt = matrices(trials["new_test"])
    u = {
        "people": labels(trials["train"]),
        **{k: sim[k][ix].argmax(1) for k in ["auto", "ensemble", "human"]},
    }
    w = bootstrap(trials["new_test"])
    correct = {}
    error = {}
    for label in ["pose", "ensemble"]:
        x = embed(sim[label], tr)
        p = {"base": (x @ x.T).numpy(), **{key: fit(x, ix, y) for key, y in u.items()}}
        for tag, scores in p.items():
            name = label + "_" + tag
            correct[name] = (scores[tt].argmax(1) == labels(trials["new_test"])).astype(
                float
            )
            error[name] = knn_error(scores[np.ix_(te, tr)][None], truth, tr, te)[0]
    n = len(te)
    t = np.random.default_rng(92115).multinomial(n, [1 / n] * n, size=4000) / n
    out = {
        "acc": {k: round(v.mean(), 4) for k, v in correct.items()},
        "gains": gains(compare(correct), w),
        "retrieval": {k: v.mean(axis=0).round(4).tolist() for k, v in error.items()},
        "error_reduction": {
            name: gains(compare({k: -v[:, i] for k, v in error.items()}), t)
            for i, name in enumerate(SCORES)
        },
    }
    Path("contrastive.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
