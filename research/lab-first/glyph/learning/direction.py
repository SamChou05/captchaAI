"""Exploratory directional residual correction of a frozen prototype-distance verifier."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn import SEEDS, SIZES, acquire, counts, f1, load
from reader import evidence


def representation(cache, names):
    raw = np.load(cache)
    covered = raw["covered"]
    assert np.array_equal(names, raw["sample_id"][covered])
    delta = (
        raw["image_embedding"][covered] - raw["nearest_prototype_embedding"][covered]
    )
    return delta / np.linalg.norm(delta, axis=1, keepdims=True)


def adjust(x, margin, labels, ix, test):
    train = x[ix]
    target = np.column_stack(
        [2 * label[ix].astype(float) - 1 - margin[ix] for label in labels]
    )
    lam = 10
    if len(ix) < train.shape[1]:
        cov = train @ train.T
        alpha = solve(cov + lam * np.eye(len(ix)), target, assume_a="pos")
        beta = train.T @ alpha
    else:
        cov = train.T @ train
        beta = solve(
            cov + lam * np.eye(train.shape[1]), train.T @ target, assume_a="pos"
        )
    return (margin[test, None] + x[test] @ beta).T


def collect(y, folds, groups, score, features, budget, seeds, votes=None):
    fixed = score > 0
    labels = {"human": y, "pseudo": fixed}
    if votes is not None:
        labels["reader"] = np.where(votes == 0.5, fixed, votes > 0.5)
    margin = np.tanh(0.5 * score)
    scalar = np.column_stack([np.ones(len(y)), margin])
    scores = defaultdict(list)
    case_counts = defaultdict(list)
    presorted = {}
    for fold in np.unique(folds):
        ix = np.flatnonzero(folds != fold)
        test = folds == fold
        presorted[fold] = adjust(features, margin, [fixed], ix, test)[0]
    for seed in seeds:
        out = defaultdict(lambda: np.zeros(len(y)))
        out["fixed"] = margin
        for fold in np.unique(folds):
            test = folds == fold
            if votes is None:
                ix, _ = acquire(
                    np.flatnonzero(~test), abs(score), budget, 4000 * fold + seed
                )
            else:
                ix = np.flatnonzero(np.isfinite(votes) & ~test)
                assert len(ix) == budget
            for key, x in [("direction", features), ("scalar", scalar)]:
                pred = adjust(x, margin, labels.values(), ix, test)
                for source, p in zip(labels, pred, strict=True):
                    out[source + "_" + key][test] = p
            out["all_pseudo_direction"][test] = presorted[fold]
        for key, values in out.items():
            tp = 0
            ap = []
            for fold in np.unique(folds):
                batch = folds == fold
                n = int(fixed[batch].sum())
                alerts = np.argsort(-values[batch])[:n]
                tp += int(y[batch][alerts].sum())
                ap.append(average_precision_score(y[batch], values[batch]))
            scores[key].append((tp, np.mean(ap)))
            case_counts[key].append(counts(y, values > 0, groups))
    return summarize(scores, case_counts)


def summarize(scores, group_counts):
    n_groups = group_counts["fixed"][0].shape[0]
    draw = np.random.default_rng(910).multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), 2000
    )
    table = {}
    boots = {}
    for key, counts_list in group_counts.items():
        mean = np.mean(counts_list, axis=0)
        tp, fp, fn = mean.sum(0)
        same_queue, ap = np.mean(scores[key], axis=0)
        boots[key] = f1(draw @ mean)
        table[key] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "F1": f1(mean.sum(0)),
            "AP": ap,
            "hits_at_same_alerts": same_queue,
            "seed_F1_10_90": np.percentile(
                f1(np.sum(counts_list, axis=1)), [10, 90]
            ).tolist(),
        }
    for key, values in boots.items():
        diff = boots["human_direction"] - values
        table[key]["ci_direction_human_minus_this"] = np.percentile(
            diff, [2.5, 97.5]
        ).tolist()
    return table


def run(args):
    y, folds, group, features = load(args.data)
    names = [
        json.loads(line)["sample_id"] for line in args.data.read_text().splitlines()
    ]
    x = representation(args.embeddings, names)
    score = features[:, 0]
    if args.answers:
        votes, _ = evidence(args.mapping, args.answers, names)
        return collect(y, folds // 2, group, score, x, 128, [0], votes=votes)
    return {str(n): collect(y, folds, group, score, x, n, SEEDS) for n in SIZES}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("embeddings", type=Path)
    p.add_argument("--mapping", type=Path)
    p.add_argument("--answers", type=Path)
    print(json.dumps(run(p.parse_args()), indent=2))
