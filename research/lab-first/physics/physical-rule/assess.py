"""Matched labels for a rule and an overall physics rating, with held-out prompt ranking."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix


def get_pairs(data):
    rows = defaultdict(list)
    for i in np.flatnonzero(data["split"] == "test"):
        rows[data["pair"][i]].append(i)
    pairs = np.array(list(rows.values()))
    assert pairs.shape == (96, 2)
    return pairs.T


def make_targets(data, train):
    # Convert rule response to a score for ‘followed’ and PC to [0,1].
    targets = {}
    for name, values in data.items():
        if not name.endswith(("_pc", "_rule")):
            continue
        if not np.isfinite(values[train]).all():
            continue
        targets[name] = (values - 1) / 4 if name.endswith("_pc") else values[:, 0]
    targets["human_binary"] = (data["human_pc"] >= 4).astype(float)
    if "codex_pc" in targets and "qwen_pc" in targets:
        for metric in ("pc", "rule"):
            targets["ensemble_" + metric] = (
                targets["codex_" + metric] + targets["qwen_" + metric]
            ) / 2
    return targets


def kernels(data, train):
    parts = {}
    if "dino" in data:
        parts["visual"] = data["dino"]
    if "pe" in data:
        parts["pe"] = data["pe"]
    items = [v for k, v in data.items() if k in ("qwen_rule", "qwen_pc_dist")]
    if items:
        x = np.column_stack(items)
        z = (x - x[train].mean(0)) / np.maximum(x[train].std(0), 0.05)
        parts["qwen"] = z @ z.T / 10
        if "visual" in parts:
            parts["joint"] = parts["qwen"] + parts["visual"]
    return parts


def ridge(kernel, ix, targets):
    k = kernel[:, ix]
    k = k - k.mean(1, keepdims=True)
    k = k - k[ix].mean(0)
    y = targets[ix]
    return k @ np.linalg.solve(k[ix] + np.eye(len(ix)), y - y.mean(axis=0)) + y.mean(
        axis=0
    )


def adjust(data, train, targets, budget):
    responses = np.column_stack(list(targets.values()))
    output = defaultdict(list)
    for seed in range(1 if budget == len(train) else 20):
        ix = np.random.default_rng(5719 + seed).permutation(train)[:budget]
        for method, kernel in kernels(data, ix).items():
            fits = ridge(kernel, ix, responses)
            for k, pred in zip(targets, fits.T, strict=True):
                output[f"{method}/{k}"].append(pred)
    return {k: np.stack(x) for k, x in output.items()}


def direct(data):
    scores = {}
    for name, values in data.items():
        if name.startswith("human"):
            continue
        if name.endswith("_pc") or name == "phyprobe":
            scores[name] = values[None, :]
        elif name.endswith("_rule") or name == "qwen_still":
            scores[name] = values[None, :, 0]
    return scores


def cohort(data):
    a, b = get_pairs(data)
    pc = data["human_pc"]
    state = data["human_rule"].argmax(1)
    valid = state == 0
    ab = ((state[a] == 0) & (state[b] == 1)) | ((state[b] == 0) & (state[a] == 1))
    gap = pc[a] - pc[b]
    gs = data["generator"]
    known = set(gs[data["split"] == "train"])
    both_unseen = np.array(
        [x not in known and y not in known for x, y in zip(gs[a], gs[b], strict=True)]
    )
    either_unseen = np.array(
        [x not in known or y not in known for x, y in zip(gs[a], gs[b], strict=True)]
    )
    return (
        a,
        b,
        {
            "pc": (gap != 0, gap),
            "pc_gap2": (abs(gap) >= 2, gap),
            "pc_both_unseen": (both_unseen & (gap != 0), gap),
            "pc_either_unseen": (either_unseen & (gap != 0), gap),
            "rule": (ab, valid[a].astype(int) - valid[b]),
        },
    )


def selection(data, scores):
    a, b, conditions = cohort(data)
    metrics = {}
    outcomes = {}
    for name, pred in scores.items():
        if not np.isfinite(pred[:, np.r_[a, b]]).all():
            continue
        y = data["human_pc"][np.r_[a, b]]
        p = pred[:, np.r_[a, b]]
        rho = [spearmanr(y, z).statistic for z in p if np.ptp(z) > 0]
        metrics[name] = {"spearman": float(np.mean(rho)) if rho else None}
        for task, (mask, target) in conditions.items():
            delta = pred[:, a[mask]] - pred[:, b[mask]]
            correct = (np.sign(delta * target[mask]) + 1) / 2
            metrics[name][task] = float(np.mean(correct)) if mask.any() else None
            if task == "pc":
                outcomes[name] = correct.mean(axis=0)
    return metrics, outcomes


def differences(outcomes, base):
    # 96 prompts each with one pair. Conditional on non-tied PC ratings.
    n = len(next(iter(base.values())))
    draws = np.random.default_rng(3).integers(n, size=(5000, n))
    table = {}
    for k, value in outcomes.items():
        if "human_" not in k:
            continue
        method, target = k.split("/")
        controls = dict(base)
        for name in ("qwen", "codex", "ensemble"):
            key = target.replace("human", name)
            if (other := method + "/" + key) in outcomes:
                controls[other] = outcomes[other]
        if target == "human_rule":
            controls[method + "/human_pc"] = outcomes[method + "/human_pc"]
        table[k] = {}
        for key, other in controls.items():
            diff = value - other
            table[k][key] = [
                float(diff.mean()),
                *np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
            ]
    return table


def rule_results(data):
    mask = data["split"] == "test"
    truth = data["human_rule"][mask].argmax(axis=1)
    samples = {"always_followed": np.zeros(len(truth))}
    for name, v in data.items():
        if name.startswith("human"):
            continue
        if name.endswith("_rule") or name == "qwen_still":
            samples[name] = v[mask].argmax(axis=1)
    table = {}
    for name, pred in samples.items():
        mat = confusion_matrix(truth, pred, labels=[0, 1, 2])
        recall = mat.diagonal() / mat.sum(axis=1)
        table[name] = {
            "confusion": mat.tolist(),
            "accuracy": float((truth == pred).mean()),
            "mean_recall": float(recall.mean()),
        }
    return table


def run(path):
    data = dict(np.load(path))
    train = np.flatnonzero(data["split"] == "train")
    targets = make_targets(data, train)
    cond = cohort(data)[2]
    out = {
        "counts": {k: int(m.sum()) for k, (m, _) in cond.items()},
        "direct_rule": rule_results(data),
    }
    out["auto"], raw = selection(data, direct(data))
    for n in [32, 64, 128]:
        scores = adjust(data, train, targets, n)
        metrics, values = selection(data, scores)
        out[str(n)] = metrics
        if n == 128:
            out["differences"] = differences(values, raw)
    return out


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
