"""Does a prevalidated quantity description distinguish a fresh person from a visual model?"""

import json
import sys
from itertools import permutations

import numpy as np


def summarize(mask, match, family):
    _, group = np.unique(family, return_inverse=True)
    denom = np.bincount(group, weights=mask.mean(1))
    draws = np.random.default_rng(852).integers(len(denom), size=(5000, len(denom)))
    out = {"coverage": mask.mean()}
    if not mask.any():
        return out
    totals = denom[draws].sum(1)

    def metric(correct):
        v = np.bincount(group, weights=(mask * correct).mean(1))
        boot = v[draws].sum(1)[totals > 0] / totals[totals > 0]
        return [v.sum() / denom.sum(), *np.percentile(boot, [2.5, 97.5])]

    for k, v in match.items():
        out[k] = metric(v)
        if k != "human":
            out["diff_" + k] = metric(match["human"].astype(float) - v)
    return out


def verify(d):
    models = {m: d[m] for m in ["qwen", "codex", "molmo", "threshold", "checked"] if m in d}
    models["mix"] = np.mean(list(models.values()), axis=0)
    votes = d["answers"]
    report = {}
    for k in range(5):
        rotations = np.array(list(permutations(range(5), k + 1)))
        panel = votes[:, rotations[:, :k]]
        pick = votes[:, rotations[:, k]]
        for coarse in [False, True] if k == 2 else [False]:
            observations = panel
            visitor = pick
            options = {n: p.argmax(1)[:, None] for n, p in models.items()}
            if coarse:
                observations = panel >= 2
                visitor = pick >= 2
                options = {n: p[:, 2:].sum(1)[:, None] > 0.5 for n, p in models.items()}
            if k:
                key = observations[:, :, 0]
                mask = (key[:, :, None] == observations).all(-1)
            else:
                key = d["target"][:, None]
                mask = np.ones(pick.shape, bool)
            match = {n: z == key for n, z in options.items()}
            match["human"] = visitor == key
            name = "coarse_presence" if coarse else "exact"
            report[f"{name}_{k}"] = summarize(mask, match, d["family"])
    return report


if __name__ == "__main__":
    with np.load(sys.argv[1]) as file:
        d = dict(file)
    test = d["model"] == "muse_b"
    groups = d["family"] >= 15
    out = {}
    for name, mask in [("single_entity", groups), ("double_entity", ~groups)]:
        v = {k: x[test & mask] for k, x in d.items()}
        out[name] = verify(v)
    print(json.dumps(out, indent=2))
