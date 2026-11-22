"""Matched annotation budgets for learning to select on new object categories."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import ridge, summarize
from scoring import HERE, ROOT, features, ratings, targets


def best(score):
    pick = score == score.max(axis=1, keepdims=True)
    return pick / pick.sum(axis=1, keepdims=True)


def run(path):
    x = features(path)
    c, utility, _, cat, fold, _ = targets()
    fields = {
        "cheap": np.concatenate(
            [x[k] for k in ("generator", "structure", "dino")], axis=-1
        ),
        "full": x["automatic"],
        "expanded": x["expanded"],
    }
    # Same items and equally many labels. The synthetic baseline trains on
    # the Codex ranking, the strongest individual raw judge in the first pass.
    synthetic = np.sign(x["codex"][..., 0])
    mean_vlm = x["consensus3"][..., 0]
    repeats = 64
    out = {}
    for label, field in fields.items():
        for pairs in (1, 6):
            rng = np.random.default_rng(348)
            chosen = {
                k: np.zeros(utility.shape[0])
                for k in ("automatic", "machine_consensus", "one", "three", "hybrid")
            }
            for f in np.unique(fold):
                test = fold == f
                for _ in range(repeats):
                    objects = rng.choice(np.flatnonzero(~test), 32, replace=False)
                    rows = np.repeat(objects, pairs)
                    edges = (
                        rng.integers(6, size=32)
                        if pairs == 1
                        else np.tile(np.arange(6), 32)
                    )
                    a, b = c[rows, edges].T
                    vote = rng.hypergeometric(a, b, 1)
                    extra = rng.hypergeometric(a - vote, b - (1 - vote), 2)
                    one = vote * 2 - 1
                    three = (vote + extra) * (2 / 3) - 1
                    auto = synthetic[rows, edges]
                    methods = {
                        "automatic": auto,
                        "machine_consensus": mean_vlm[rows, edges],
                        "one": one,
                        "three": three,
                        "hybrid": (auto + one) / 2,
                    }
                    for name, y in methods.items():
                        coef = ridge(
                            field[rows, edges], y, np.ones(y.shape), penalty=48
                        )
                        scores = ratings(field[test] @ coef)
                        v = (best(scores) * utility[test]).sum(1)
                        chosen[name][test] += v / repeats
            chosen["raw_codex"] = (best(ratings(x["codex"][..., 0])) * utility).sum(1)
            chosen["hi3d"] = utility[:, 0]
            out[label + "_" + str(pairs * 32)] = summarize(chosen, cat)
    return out


if __name__ == "__main__":
    result = run(HERE / "scores.npz")
    (ROOT / "learning.json").write_text(json.dumps(result, indent=2))
