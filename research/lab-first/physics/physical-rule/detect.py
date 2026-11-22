"""Does training on archived rule verdicts help detect new rule violations?"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assess import kernels, ridge


def weighted_ap(y, score, weights):
    order = np.argsort(-score)
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    weights = weights[:, order]
    tp = np.cumsum(weights * y[order], axis=1)[:, ends]
    n = np.cumsum(weights, axis=1)[:, ends]
    gained = np.diff(tp, axis=1, prepend=0)
    precision = tp / np.maximum(n, 1)
    return (precision * gained).sum(axis=1) / np.maximum(1, tp[:, -1])


def hits(y, pred, k):
    cutoff = np.sort(pred)[-k]
    rest = k - np.sum(pred > cutoff)
    return y[pred > cutoff].sum() + rest * y[pred == cutoff].mean()


def measurements(y, p):
    clipped = np.clip(p, 1e-8, 1.0)
    clipped /= clipped.sum(axis=1, keepdims=True)
    positive = y[:, 1]
    return {
        "AP": average_precision_score(positive, p[:, 1]),
        "auc": roc_auc_score(positive, p[:, 1]),
        "brier": np.mean(np.sum((clipped - y) ** 2, axis=1)),
        "hit20": hits(positive, p[:, 1], 20),
        "agreement": np.mean(p.argmax(1) == y.argmax(1)),
    }


def preds(d):
    train = np.flatnonzero(d["split"] == "train")
    source = {k: v for k, v in d.items() if k.endswith("_rule")}
    source["ensemble_rule"] = (d["codex_rule"] + d["qwen_rule"]) / 2
    result = {k: v for k, v in source.items() if k != "human_rule"}
    kers = kernels(d, train)
    # Let human labels and automatic labels calibrate both generalist judges.
    # Additional, stronger diagnostic excludes the official evaluator on train.
    merged = np.column_stack((d["codex_rule"], d["codex_pc"]))
    merged = (merged - merged[train].mean(0)) / np.maximum(0.05, merged[train].std(0))
    kers["two_judges"] = kers["qwen"] + merged @ merged.T / 10
    for method, kernel in kers.items():
        for label, observed in source.items():
            if np.isfinite(observed[train]).all():
                result[method + "/" + label] = ridge(kernel, train, observed)
    return result


def analyze(data):
    test = data["split"] == "test"
    truth = data["human_rule"][test]
    pairs, ix = np.unique(data["pair"][test], return_inverse=True)
    w = np.random.default_rng(3).multinomial(
        len(pairs), np.full(len(pairs), 1 / len(pairs)), size=2000
    )[:, ix]
    table = {}
    ap = {}
    for name, values in preds(data).items():
        p = values[test]
        table[name] = measurements(truth, p)
        ap[name] = weighted_ap(truth[:, 1], p[:, 1], w)
    changes = {}
    for name, base in ap.items():
        if not name.endswith("human_rule"):
            continue
        mode = name.split("/")[0]
        diff = {}
        for other, v in ap.items():
            if "/" not in other or (other.startswith(mode + "/") and other != name):
                diff[other] = [
                    table[name]["AP"] - table[other]["AP"],
                    *np.percentile(base - v, [2.5, 97.5]).tolist(),
                ]
        changes[name] = diff
    return {"scores": table, "delta_AP": changes}


if __name__ == "__main__":
    print(json.dumps(analyze(dict(np.load(sys.argv[1]))), indent=2))
