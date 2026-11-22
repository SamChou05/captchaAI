"""Calculate paired differences and uncertainty across held-out source families."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import mode

ARMS = [
    "E16",
    "W16",
    "E64",
    "W64",
    "W64+E64",
    "W64+W64",
    "Wall",
    "Wall+E64",
    "Wall+P64",
    "Wall+E16",
    "Wall+uncertainE16",
    "Wall+uncertainP16",
]
PAIRED = [
    ("E16", "W16"),
    ("E64", "W64"),
    ("W64+E64", "W64+W64"),
    ("Wall+E64", "Wall"),
    ("Wall+E64", "Wall+P64"),
    ("Wall+uncertainE16", "Wall+uncertainP16"),
    ("Wall+uncertainE16", "Wall+E16"),
    ("Wall+uncertainE16", "Wall"),
]
NBOOT = 3000


def weights(groups):
    ids, group = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(117)
    count = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=NBOOT)
    return count[:, group]


def summarize(scores, group, labels=None):
    w = weights(group)
    if labels is not None:
        w = w.astype(float)
        for c in np.unique(labels):
            keep = labels == c
            w[:, keep] /= np.maximum(1, w[:, keep].sum(axis=1, keepdims=True))
        point = 1 / np.bincount(labels)[labels]
    else:
        point = np.ones(len(group))
    w = w / w.sum(axis=1, keepdims=True)
    point = point / point.sum()

    def stat(v):
        draws = v @ point
        boot = w @ v.mean(0)
        return {
            "mean": draws.mean(),
            "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "draw_sd": draws.std(ddof=1),
        }

    return {
        "items": len(group),
        "groups": len(np.unique(group)),
        "arms": {a: stat(v) for a, v in scores.items()},
        "differences": {
            f"{a} minus {b}": stat(scores[a] - scores[b]) for a, b in PAIRED
        },
    }


def report(path, labels):
    data = np.load(path)
    gold = {r["pair_id"]: r["action"] for r in map(json.loads, labels.open())}
    truth = np.array(
        [{"left": 1, "right": -1, "tie": 0}[gold[x]] for x in data["w_ids"]]
    )
    decisive = truth != 0
    desired = data["w_classes"][data["prefix"]]
    harder = (mode(data["Wall_rec"], axis=0).mode != desired).reshape(-1, 2).any(-1)
    out = {}
    ec = data["e_classes"]
    correct = {a: (data[a + "_ext"] == ec).astype(float) for a in ARMS}
    out["external"] = summarize(correct, data["e_groups"])
    hard = mode(data["Wall_ext"], axis=0).mode != ec
    out["external_hard"] = summarize(
        {k: v[:, hard] for k, v in correct.items()}, data["e_groups"][hard]
    )
    out["external_balanced"] = summarize(correct, data["e_groups"], ec)
    correct = {a: (data[a + "_rec"] == desired).astype(float) for a in ARMS}
    out["command"] = summarize(correct, np.repeat(data["w_groups"], 2))
    for section in ["prefix", "full"]:
        for mask, name in [(decisive, section), (decisive & harder, section + "_hard")]:
            correctness = {}
            for arm in ARMS:
                a = data[arm + "_" + section]
                m = (a[:, ::2] - a[:, 1::2]) * truth
                correctness[arm] = ((np.sign(m) + 1) / 2)[:, mask]
            out[name] = summarize(correctness, data["w_groups"][mask])
    out["acquisition_teacher_accuracy"] = {
        k: data[k].mean()
        for k in ("teacher_pool_accuracy", "teacher_uncertain_accuracy")
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    result = report(root / "external/scores.npz", root / "worldreward/labels.jsonl")
    (root / "external/metrics.json").write_text(json.dumps(result, indent=2) + "\n")
