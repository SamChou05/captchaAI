"""Paired comparison of buying a vote with adding another visual model."""

import json
import sys

import numpy as np

from evaluate import ROOT, Clusters, extra_loss, load, loss, predict, take, weight
from transfer import STACK


def compare(data, blind):
    after = STACK.copy()
    before = ["c", "hierarchy", "dino"]
    if blind:
        before = STACK.copy()
        after.append("codex")
    d = take(data, np.logical_and.reduce([np.isfinite(data[k]) for k in after]))
    cal = d["split"] == ("train" if blind else "eval")
    test = d["split"] == "test"
    held = take(d, test)
    metrics = {}
    for name, features in [("old", before), ("new", after)]:
        p = predict(d, features, cal)
        w = weight(d, p, cal, "human")
        metrics[name] = loss(held["m"], p[test])
        metrics[name + "_vote"] = extra_loss(held, p[test], w, "human")
    pairs = [
        ("old_vote", "new"),
        ("new_vote", "new"),
        ("new", "old"),
        ("old_vote", "old"),
    ]
    clusters = Clusters(held["app"])
    return {
        "n": len(held["app"]),
        "metrics": {
            n: {k: v.mean() for k, v in vals.items()} for n, vals in metrics.items()
        },
        "differences": {
            a + " minus " + b: {
                k: clusters.interval(v - metrics[b][k]) for k, v in metrics[a].items()
            }
            for a, b in pairs
        },
    }


if __name__ == "__main__":
    d = load()
    report = {"qwen_over_dino": compare(d, False), "codex_over_qwen": compare(d, True)}
    path = ROOT / "alternative.json"
    if "--check" in sys.argv:
        assert json.loads(path.read_text()) == report
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
