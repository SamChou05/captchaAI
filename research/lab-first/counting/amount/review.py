"""Does reviewing the top image improve best-of-five selection on an amount prompt?"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quick import tuning


def compare(d):
    cutoff = tuning(d)
    probs = d["numeric"]
    threshold = np.column_stack(
        [
            probs[:, 0],
            np.zeros(len(probs)),
            probs[:, 1 : cutoff + 1].sum(1),
            probs[:, cutoff + 1 :].sum(1),
            np.zeros(len(probs)),
        ]
    )
    pred = {
        "threshold": threshold,
        "qwen": d["qwen"],
        "codex": (d["codex"] + d["qwen"]) / 2,
        "mix": (threshold + d["codex"] + d["qwen"]) / 3,
    }
    target = d["target"]
    match = d["answers"] == target[:, None]
    out = {}
    for model in ["muse_b", "dalle_3"]:
        pool = d["generator"] == model
        names = np.unique(d["family"][pool])
        draw = np.random.default_rng(385).integers(len(names), size=(5000, len(names)))
        out[model] = {}
        for judge, p in pred.items():
            val = []
            for f in names:
                decisions = []
                for question in [0, 2, 3]:
                    items = np.flatnonzero(
                        pool & (d["family"] == f) & (target == question)
                    )
                    if len(items) != 5:
                        continue
                    order = items[np.argsort(-p[items, question], kind="stable")]
                    lead, backup = order[:2]
                    for i, w in enumerate(d["workers"][lead]):
                        first = match[lead, d["workers"][lead] != w].mean()
                        second = match[backup, d["workers"][backup] != w].mean()
                        chosen = first if match[lead, i] else second
                        decisions.append([first, chosen])
                val.append(np.mean(decisions, axis=0))
            a, b = np.array(val).T
            bounds = np.percentile((b - a)[draw].mean(1), [2.5, 97.5])
            out[model][judge] = [a.mean(), b.mean(), (b - a).mean(), *bounds]
    return out


if __name__ == "__main__":
    with np.load(sys.argv[1]) as d:
        print(json.dumps(compare(dict(d)), indent=2))
