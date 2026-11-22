"""Train on the same R4 screens, using human or blinded generalist success as labels."""

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import ridge


def run(data, choices):
    mask = data["phase"] == 4
    keys = data["id"][mask]
    target = data["target"][mask]
    who = data["listener"][mask]
    shape = data["gt_target"][mask]
    text = data["chat"][mask]
    x = data["features"][mask]
    success = (data["human"][mask] == target).astype(float)
    own = x[:, list(data["columns"]).index("self_p")]
    available = np.array([s in choices for s in keys])
    assert available.sum() > 20
    human = success[available]
    machine = np.array([choices[s] for s in keys[available]]) == target[available]
    labels = np.column_stack([human, machine, own[available]])
    # Test only on shapes outside the entire audit's target set.
    test = ~np.isin(shape, shape[available])
    grouped = defaultdict(list)
    for i in np.flatnonzero(test):
        grouped[shape[i]].append(i)
    worker_pair = defaultdict(list)
    for items in grouped.values():
        for i, j in itertools.combinations(items, 2):
            if who[i] != who[j] and text[i] != text[j]:
                worker_pair[tuple(sorted((who[i], who[j])))].append((i, j))
    sizes = []
    scores = defaultdict(list)
    for workers, records in worker_pair.items():
        keep = ~np.isin(who[available], workers)
        sizes.extend([int(keep.sum())] * len(records))
        ids = np.array(records)
        xpair = x[ids.ravel()]
        preds = ridge(x[available][keep], labels[keep], xpair)
        preds = np.column_stack([preds, own[ids.ravel()], np.zeros(len(xpair))])
        diff = preds[::2] - preds[1::2]
        prob = (1 + np.sign(diff)) / 2
        for (i, j), vote in zip(records, prob):
            scores[shape[i]].append(success[i] * vote + success[j] * (1 - vote))
    items = np.array([np.mean(z, axis=0) for z in scores.values()])
    draw = np.random.default_rng(316514).integers(len(items), size=(5000, len(items)))
    out = {
        "matched_train_pool": int(available.sum()),
        "labels_per_fit": np.percentile(sizes, [0, 50, 100]).tolist(),
        "test_pool": int(test.sum()),
        "eval_shapes": len(items),
        "pairs": len(sizes),
    }
    for i, k in enumerate(["human", "modern", "self_soft", "own_direct", "random"]):
        z = items[:, 0] - items[:, i]
        out[k] = {
            "success": items[:, i].mean(),
            "delta_human": [z.mean(), *np.percentile(z[draw].mean(1), [2.5, 97.5])],
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("features")
    ap.add_argument("choices", type=Path)
    opt = ap.parse_args()
    choices = {
        r["id"]: r["choice"]
        for r in map(json.loads, opt.choices.read_text().splitlines())
    }
    with np.load(opt.features) as d:
        print(json.dumps(run(d, choices), indent=2))
