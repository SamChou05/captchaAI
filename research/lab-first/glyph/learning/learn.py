"""Replay small labeled validation sets against the frozen TextVerifier specialist."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

SIZES = (32, 128, 512)
SEEDS = range(20)
ARMS = (
    "fixed",
    "human_threshold",
    "human_head",
    "specialist_threshold",
    "specialist_head",
)


def acquire(pool, distance, count, seed):
    """Approximate half uniform, half boundary by sampling nonoverlapping strata."""
    ordered = pool[np.argsort(distance[pool], kind="stable")]
    band, other = np.split(ordered, [round(len(pool) / 5)])
    # Draw a reusable prefix in each stratum so budgets are nested.
    rng = np.random.default_rng(seed)
    if not 2 <= count <= len(pool) or len(band) == 0:
        raise ValueError("Budget must fit the pool and reach both strata")
    num_boundary = min(round(0.6 * count), len(band))
    a = rng.permutation(band)[:num_boundary]
    b = rng.permutation(other)[: count - num_boundary]
    index = np.concatenate((a, b))
    weights = np.repeat((len(band) / len(a), len(other) / len(b)), (len(a), len(b)))
    return index, weights / weights.mean()


def threshold(values, labels, weights):
    """Maximize weighted F1 on validation votes. Favor the default zero if tied."""
    if not np.any(labels):
        return 0.0
    order = np.argsort(-values)
    sorted_values = values[order]
    choice = np.flatnonzero(np.r_[sorted_values[:-1] > sorted_values[1:], True])
    cumulative = np.cumsum(weights[order] * labels[order])
    total = np.cumsum(weights[order])
    f = 2 * cumulative[choice] / (total[choice] + cumulative[-1])
    lower = np.r_[sorted_values[1:], -np.inf][choice]
    upper = sorted_values[choice]
    # A threshold t predicts positive for scores strictly greater than t.
    midpoint = (lower + upper) / 2
    midpoint[-1] = np.nextafter(upper[-1], -np.inf)
    midpoint[(lower <= 0) & (upper > 0)] = 0
    candidates = midpoint[f >= f.max() - 1e-12]
    return candidates[np.argmin(np.abs(candidates))]


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    error = np.array([r["render_error"] for r in rows], dtype=bool)
    ratio = np.array([r["ratio"] for r in rows])
    score = np.log(np.maximum(ratio, 1e-8))
    folds = np.array([r["fold"] for r in rows])
    _groups, group_index = np.unique([r["group"] for r in rows], return_inverse=True)
    counts = Counter(r["image_id"] for r in rows)
    w, h = np.array([(r["width"], r["height"]) for r in rows]).T
    features = np.column_stack(
        [
            score,
            np.log(w * h),
            np.abs(np.log(w / h)),
            np.log([counts[r["image_id"]] for r in rows]),
        ]
    )
    return error, folds, group_index, features


def fit(features, target, reviewed, weights):
    if len(np.unique(target)) < 2:
        return features[:, 0]
    x = features[reviewed]
    mean = np.average(x, weights=weights, axis=0)
    sd = np.sqrt(np.average((x - mean) ** 2, weights=weights, axis=0))
    norm = (features - mean) / np.maximum(sd, 1e-6)
    model = LogisticRegression(C=1)
    model.fit(norm[reviewed], target, sample_weight=weights)
    return model.decision_function(norm)


def rank_hits(y, score, alerts):
    return y[np.argsort(-score, kind="stable")[:alerts]].sum()


def counts(y, pred, group):
    outcomes = (pred & y, pred & ~y, ~pred & y)
    return np.column_stack(
        [np.bincount(group, weights=outcome) for outcome in outcomes]
    )


def f1(arr):
    tp, fp, fn = np.moveaxis(arr, -1, 0)
    return 2 * tp / (2 * tp + fp + fn)


def compare(group_counts, aps, draw):
    # Pool all 4 out-of-fold predictions, average counts over 20 training seeds.
    table = {}
    boot = {}
    for arm, entries in group_counts.items():
        mean = np.mean(entries, axis=0)
        tp, fp, fn = mean.sum(0)
        seed_f1 = f1(np.array(entries).sum(axis=1))
        table[arm] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "F1": f1(mean.sum(0)),
            "AP": np.mean(aps[arm]),
            "seed_F1_10_90": np.percentile(seed_f1, [10, 90]).tolist(),
        }
        boot[arm] = f1(draw @ mean)
    for arm in group_counts:
        diff = boot[arm] - boot["fixed"]
        table[arm]["ci_vs_fixed"] = np.percentile(diff, [2.5, 97.5]).tolist()
    table["human_head"]["ci_vs_specialist_head"] = np.percentile(
        boot["human_head"] - boot["specialist_head"], [2.5, 97.5]
    ).tolist()
    return table


def run(data):
    error, folds, groups, features = load(data)
    score = features[:, 0]
    machine = score > 0
    n_groups = int(np.max(groups)) + 1
    draw = np.random.default_rng(910).multinomial(
        n_groups, np.ones(n_groups) / n_groups, size=2000
    )
    output = {}
    for budget in SIZES:
        group_counts = {arm: [] for arm in ARMS}
        aps = {arm: [] for arm in ARMS}
        hits = {arm: 0 for arm in ARMS}
        defects = []
        for seed in SEEDS:
            pred = {arm: np.zeros_like(error) for arm in ARMS}
            pred["fixed"] = machine
            for fold in np.unique(folds):
                pool = np.flatnonzero(folds != fold)
                test = folds == fold
                index, weights = acquire(pool, abs(score), budget, 4000 * fold + seed)
                defects.append(int(error[index].sum()))
                ap = average_precision_score(error[test], score[test])
                aps["fixed"].append(ap)
                n_alerts = int(machine[test].sum())
                raw_hits = rank_hits(error[test], score[test], n_alerts)
                hits["fixed"] += raw_hits
                for source, labels in [("human", error), ("specialist", machine)]:
                    target = labels[index]
                    arm = source + "_threshold"
                    cut = threshold(score[index], target, weights)
                    pred[arm][test] = score[test] > cut
                    aps[arm].append(ap)
                    hits[arm] += raw_hits
                    arm = source + "_head"
                    value = fit(features, target, index, weights)
                    cut = threshold(value[index], target, weights)
                    pred[arm][test] = value[test] > cut
                    aps[arm].append(average_precision_score(error[test], value[test]))
                    hits[arm] += rank_hits(error[test], value[test], n_alerts)
            for arm in ARMS:
                group_counts[arm].append(counts(error, pred[arm], groups))
        output[str(budget)] = compare(group_counts, aps, draw)
        for arm in ARMS:
            output[str(budget)][arm]["hits_at_same_alerts"] = hits[arm] / len(SEEDS)
        output[str(budget)]["mean_defects_reviewed"] = np.mean(defects)
    oracle = threshold(score, error, np.ones(len(error)))
    output["oracle_threshold"] = {
        "ratio": float(np.exp(oracle)),
        "F1": f1(counts(error, score > oracle, groups).sum(0)),
    }
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    print(json.dumps(run(ap.parse_args().data), indent=2))
