"""Marginal value of one human response for predicting another person's quantity judgment."""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from adapt import OLD, model_inputs

keys = root.parent / "keys"
if not keys.is_dir():
    keys = root.parent / "number-key"
sys.path.insert(0, str(keys))
from value import fit
from verify import summary


def prior(data):
    test = ~np.isin(data["generator"], OLD)
    _, _, raw = model_inputs(data)
    target = data["target"]
    who = data["workers"]
    match = data["votes"] == target[:, None]
    features = [np.eye(3)[target]]
    for model in ["qwen", "codex", "numeric"]:
        p = raw[model]
        features += [p, p[np.arange(len(target)), target, None]]
    x = np.column_stack(features)
    worker = who[test]
    est = np.zeros(worker.shape)
    mass = np.zeros(worker.shape)
    for v in np.unique(worker):
        p, k = fit(x, match, ~test, who != v)
        ind = worker == v
        est[ind] = np.broadcast_to(p[:, None], worker.shape)[ind]
        mass[ind] = k
    d = {k: val[test] for k, val in data.items()}
    d.update(init=est, mass=mass, match=match[test])
    return d


def assess(d):
    d = prior(d)
    target = d["target"]
    votes = d["votes"]
    out = {}
    for k in [0, 2]:
        idx = np.array(list(itertools.permutations(range(5), k + 2)))
        panel = votes[:, idx[:, :k]]
        answer = votes[:, idx[:, k]]
        true = d["match"][:, idx[:, k + 1]]
        mass = d["mass"][:, idx[:, k + 1]]
        mean = d["init"][:, idx[:, k + 1]]
        a = mean * mass + (panel == target[:, None, None]).sum(axis=2)
        denom = mass + k
        before = a / denom
        post = (a + (answer == target[:, None])) / (denom + 1)
        v0 = (before - true) ** 2
        v1 = (post - true) ** 2
        measures = {"before": v0, "after": v1, "reduction": v0 - v1}
        if k:
            same = panel[:, :, 0] == panel[:, :, 1]
            coarse = (panel[:, :, 0] > 0) == (panel[:, :, 1] > 0)
            pass_check = (answer > 0) == (panel[:, :, 0] > 0)
            measures.update(
                human_pass=pass_check,
                always_positive=(panel[:, :, 0] > 0),
                accepted_coarse_reduction=(v0 - v1) * pass_check,
            )
            copy = (a + (panel == target[:, None, None]).mean(axis=2)) / (denom + 1)
            measures["gain_vs_repeat"] = (copy - true) ** 2 - v1
            masks = {"coarse": coarse, "exact": same, "split": coarse & ~same}
        else:
            masks = {"fresh": np.ones_like(true)}
        for name, mask in masks.items():
            out[name] = summary(mask, measures, d["family"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data")
    opt = ap.parse_args()
    with np.load(opt.data) as file:
        data = dict(file)
    print(json.dumps(assess(data), indent=2))
