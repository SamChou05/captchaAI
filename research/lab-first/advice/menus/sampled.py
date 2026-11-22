"""Compare feedback to discrete simulated clicks at exactly the same sample size."""

import json
from pathlib import Path

import numpy as np
from behavior import features, fit_category, onehot, template
from dataset import WIDTH, Dataset
from policy import affine, evaluate, interval, measures, structural


def synth(d):
    f = features(d)
    types = {"history_draw": template(d, 10), "qwen_draw": d.qmenu}
    models = {k: [] for k in types}
    rng = np.random.default_rng(55123)
    sim = np.random.default_rng(66134)
    for _ in range(100):
        i = rng.choice(d.n, 128, replace=False)
        a = rng.integers(len(WIDTH), size=128)
        u = sim.random((128, 1))
        for k, v in types.items():
            val = v[i, a]
            idx = (val.cumsum(1) >= u).argmax(1)
            models[k].append(fit_category(f[i, a], d.inside[i, a], onehot(idx)))
    return {k: np.stack(v) for k, v in models.items()}


def run():
    test = Dataset("test")
    models = synth(Dataset("train"))
    models["person"] = np.load("beta.npz")["person"]
    scores = {k: affine(k, structural(test, b), test) for k, b in models.items()}
    raw = evaluate(scores, *measures(test, 1500))
    diffs = {}
    for k in ["history_draw", "qwen_draw"]:
        diffs[k] = {
            m: interval(z - raw[k][m], 1 if "brier" in m else 100)
            for m, z in raw["person"].items()
        }
    return dict(
        scores={k: {m: v[0] for m, v in s.items()} for k, s in raw.items()},
        differences=diffs,
    )


if __name__ == "__main__":
    Path("sampled.json").write_text(json.dumps(run(), indent=2) + "\n")
