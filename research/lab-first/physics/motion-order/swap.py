"""Check how much the best automatic method depends on order of the two halves."""

import json
import sys
from pathlib import Path

import numpy as np


def infer(weight):
    from judge import Qwen, state

    net = Qwen(weight)
    rows = json.loads(Path("panel.json").read_text())
    target = Path("qwen_swap.jsonl")
    done = (
        {x["case"] for x in map(json.loads, target.read_text().splitlines())}
        if target.exists()
        else set()
    )
    flip = np.random.default_rng(31588).integers(2, size=len(rows))
    with target.open("a") as f:
        for row in rows:
            i = row["case"]
            if i in done:
                continue
            reversed_names = bool(flip[i])
            a, b = row["actions"][::-1] if reversed_names else row["actions"]
            result = []
            for v in row["clips"]:
                net.cache.clear()
                data = net.encode(v["local"], "full")
                data[0] = np.roll(data[0], 4, axis=0)
                q = net.query([data], state(a, b), "ABCDEF")
                if reversed_names:
                    q = [q[k] for k in [1, 0, 3, 2, 4, 5]]
                result.append(q)
            print(json.dumps({"case": i, "scores": result}), file=f, flush=True)


def study(groups, labels):
    import features
    import metrics

    forward = np.array(
        [[row["actions"] for row in case] for case in features.scores("qwen_point")]
    )
    rotated = np.array(features.scores("qwen_swap"))
    options = {
        "original": forward,
        "swapped_halves": rotated,
        "swapped_then_corrected": rotated[:, :, [1, 0, 2, 3, 4, 5]],
    }
    pred = {}
    votes = {}
    for method, data in options.items():
        pred[method] = np.bincount(data.argmax(axis=2).ravel(), minlength=6).tolist()
        for measure in ["order", "graded", "both"]:
            score = features.delta(features.state(data)[measure])
            votes[method + "_" + measure] = metrics.classify(score, labels)
    w = metrics.weights(groups)
    matched = {}
    for group, mask in [("all", np.ones_like(labels, bool)), ("decisive", labels != 0)]:
        rates = {k: metrics.interval(w, v, mask) for k, v in votes.items()}
        gaps = {}
        for axis in ("order", "graded", "both"):
            for method in ("swapped_halves", "swapped_then_corrected"):
                k = method + "_" + axis
                gaps[k] = metrics.interval(
                    w, votes[k] - votes["original_" + axis], mask
                )
        matched[group] = dict(rates=rates, change=gaps)
    select = forward.argmax(axis=2) == 0
    d = rotated.argmax(axis=2)[select]
    return dict(
        action_codes=pred,
        original_both_in_order_count=int(select.sum()),
        rotated_codes_for_original_both=np.bincount(d, minlength=6).tolist(),
        outcomes=matched,
    )


if __name__ == "__main__":
    infer(sys.argv[1])
