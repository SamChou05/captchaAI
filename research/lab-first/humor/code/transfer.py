"""Test transferring sparse ratings to new cartoons using the specialist's frozen features."""

import json
from pathlib import Path

import numpy as np
from analyze import center, metric, votes


def panel():
    rows = json.loads(Path("ratings.json").read_text())
    cartoons = list(dict.fromkeys(r["contest"] for r in rows))
    len(cartoons)

    def field(k):
        return np.array(
            [[r[k] for r in rows if r["contest"] == cid] for cid in cartoons]
        )

    ref = field("reference")
    actual = np.stack([ref @ [1, 2, 3], ref[:, :, 2]], axis=-1) / ref.sum(-1)[..., None]
    gist = np.stack(
        [field("specialist"), field("codex"), np.log1p(field("caption_words"))], axis=-1
    )
    return cartoons, actual, gist, field("input"), field("cold")


def states(cartoons):
    old = np.load("expert.npz")
    return center(np.stack([old[str(cid)] for cid in cartoons]))


def prepare():
    ids, actual, x, inp, _cold = panel()
    n, w = x.shape[:2]
    hidden = states(ids).reshape(n * w, -1).astype("float64")
    xx = center(x).reshape(n * w, -1)
    cluster = np.repeat(np.arange(n), w)
    # Unlabeled training pool's variance per feature block. Center within each cartoon.
    kernels = []
    for f in [hidden] + [col[:, None] for col in xx.T]:
        kernels.append(f @ f.T)
    all_k = np.stack(kernels)
    components = {}
    for i in range(n):
        rows = cluster != i
        norm = np.diagonal(all_k, axis1=1, axis2=2)[:, rows].mean(axis=1)
        kernel = (all_k / norm[:, None, None]).sum(axis=0)
        components[i] = kernel
    record = {
        "codex": [metric(x[:, :, 1], actual)],
        "expert": [metric(x[:, :, 0], actual)],
        "random": [actual.mean(axis=1)],
    }
    rng = np.random.default_rng(37378)
    for _ in range(100):
        human = votes(inp, rng)
        targets = {
            "human1": human[:, :, 0],
            "human8": human[:, :, 2],
            "human32": human[:, :, 3],
            "historical": inp @ [1, 2, 3] / inp.sum(axis=-1),
            "codex_label": x[:, :, 1],
            "expert_label": x[:, :, 0],
        }
        data = np.stack(list(targets.values()), axis=-1).reshape(n * w, -1)
        cases = []
        for i in range(n):
            pool = np.flatnonzero(cluster != i)
            test = np.flatnonzero(cluster == i)
            chosen = rng.choice(pool, 64, replace=False)
            group = cluster[chosen]
            same = group[:, None] == group[None, :]
            centering = np.eye(len(chosen)) - same / same.sum(axis=1)[:, None]
            kernel = components[i]
            K = centering @ kernel[np.ix_(chosen, chosen)] @ centering
            weights = np.linalg.solve(K + np.eye(len(chosen)), centering @ data[chosen])
            score = kernel[np.ix_(test, chosen)] @ centering @ weights
            cases.append(score)
        pred = np.stack(cases)
        for idx, k in enumerate(targets):
            record.setdefault(k, []).append(metric(pred[:, :, idx], actual))
    np.savez_compressed(
        "transfer.npz", **{k: np.mean(v, axis=0) for k, v in record.items()}
    )


def summarize():
    vals = np.load("transfer.npz")
    n = len(vals["codex"])
    weights = (
        np.random.default_rng(7851).multinomial(n, np.full(n, 1 / n), size=5000) / n
    )
    return {
        k: {
            "mean": v.mean(axis=0).tolist(),
            "vs_codex": np.quantile(
                weights @ (v - vals["codex"]), [0.025, 0.975], axis=0
            ).tolist(),
            "vs_codex_label": np.quantile(
                weights @ (v - vals["codex_label"]), [0.025, 0.975], axis=0
            ).tolist(),
        }
        for k, v in vals.items()
    }
