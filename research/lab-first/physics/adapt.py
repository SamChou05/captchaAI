"""Test whether ratings of other outputs teach a frozen video representation to rank new seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import DRAWS, bootstrap, folds, independent_outcome, matrix, score


def collect(rows, folder):
    unique = sorted({k for r in rows for k in r["order"]})
    positions = {k: i for i, k in enumerate(unique)}
    # Match interleaved A/anchor and B/anchor rows to the direct labels below.
    query = [positions[r[side]] for r in rows for side in "ab"]
    anchor = [positions[r["anchor"]] for r in rows for _ in "ab"]
    z = []
    reward = []
    for k in unique:
        with np.load(folder / f"{k}.npz") as asset:
            z.append(asset["features"].astype(np.float64).ravel())
            reward.append(float(asset["score"]))
    z = np.stack(z)
    delta = z[query] - z[anchor]
    s = np.array(reward)
    return {
        "gram": (delta @ delta.T).astype("float32"),
        "diff": (s[query] - s[anchor]).reshape(-1, 2),
    }


def teacher_labels(rows, probe):
    n = len(rows)
    g = np.array([r["input"] for r in rows])
    rng = np.random.default_rng(67496)
    labels = {}
    for k in (1, 5):
        labels[f"human_{k}"] = (
            2.0 * rng.hypergeometric(g[:, :, 0], g[:, :, 1], k, size=(DRAWS, n, 2)) / k
            - 1
        )
    for name in ("codex", "kling", "peak"):
        assets = np.array([r["anchor_" + name] for r in rows])
        labels[name] = np.broadcast_to(assets, (DRAWS, n, 2))
    if probe is not None:
        assets = -np.sign(probe["diff"])
        labels["probe"] = np.broadcast_to(assets, (DRAWS, n, 2))
    return labels


def relations(gram, rule):
    raw = gram.astype("float64")
    # The derived score for A vs B uses (A-C) - (B-C).
    difference = raw[::2] - raw[1::2]
    if rule == "direct":
        source = raw
        target = difference
    else:
        source = difference[:, ::2] - difference[:, 1::2]
        target = source
    norm = np.sqrt(np.maximum(1e-12, np.diag(source)))
    return source / np.outer(norm, norm), target / norm[None, :]


def transfer(rows, latent, probe=None):
    group, splits = folds(rows)
    band = bootstrap(group)
    ys = {key: independent_outcome(rows, key) for key in ["blind", "referenced"]}
    labels = teacher_labels(rows, probe)
    preds = {}
    features = {"vjepa2": latent}
    zeroshot = {
        "WMReward": matrix(rows, ["wmreward"])[:, 0],
        "Kling": matrix(rows, ["kling_motion"])[:, 0],
        "Codex": matrix(rows, ["codex_mean"])[:, 0],
        "reference_latent": matrix(rows, ["ref_latent"])[:, 0],
    }
    if probe is not None:
        features["pe_core"] = probe
        zeroshot["PhyProbe"] = probe["diff"][:, 1] - probe["diff"][:, 0]
    for feat, data in features.items():
        for rule in ("direct", "difference"):
            rng = np.random.default_rng(67494)
            kernel, eval_kernel = relations(data["gram"], rule)
            pred = np.empty((DRAWS, len(rows), len(labels)))
            for train, test in splits:
                ids = np.unique(group[train])
                grouped = {g: train[group[train] == g] for g in ids}
                for j in range(DRAWS):
                    picked = rng.choice(ids, 32, replace=False)
                    keep = np.array([rng.choice(grouped[g]) for g in picked])
                    target = np.stack([y[j, keep] for y in labels.values()], axis=-1)
                    if rule == "direct":
                        indices = (2 * keep[:, None] + np.arange(2)).ravel()
                        target = target.reshape(len(indices), -1)
                    else:
                        indices = keep
                        target = target[:, 0] - target[:, 1]
                    k = kernel[np.ix_(indices, indices)]
                    coef = np.linalg.solve(k + np.eye(len(k)), target)
                    pred[j, test] = np.sign(eval_kernel[np.ix_(test, indices)] @ coef)
            preds[feat + "_" + rule] = dict(zip(labels, pred.transpose(2, 0, 1)))
    results = {}
    for key, y in ys.items():
        out = {}
        frozen = {name: score(y, np.sign(v)) for name, v in zeroshot.items()}
        out["zero_shot"] = {name: band(v) for name, v in frozen.items()}
        for fit, decisions in preds.items():
            wins = {name: score(y, d) for name, d in decisions.items()}
            out[fit] = {"wins": {name: band(s) for name, s in wins.items()}}
            for k in ("human_1", "human_5"):
                out[fit][k + "_minus_machine_teacher"] = {
                    name: band(wins[k] - s)
                    for name, s in wins.items()
                    if not name.startswith("human")
                }
                out[fit][k + "_minus_frozen"] = {
                    name: band(wins[k] - s) for name, s in frozen.items()
                }
        results[key] = out
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", choices=["latent", "probe8"])
    opts = parser.parse_args()
    rows = json.loads(Path("records.json").read_text())
    if opts.export:
        data = collect(rows, Path(opts.export))
        np.savez_compressed(opts.export + "-summary.npz", **data)
    else:
        latent = np.load("latent-summary.npz")
        probe = (
            np.load("probe8-summary.npz")
            if Path("probe8-summary.npz").exists()
            else None
        )
        result = transfer(rows, latent, probe)
        Path("adapt.json").write_text(json.dumps(result, indent=2) + "\n")
