"""Compare calibration from the same 128 crop labels by annotator and vision model."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn import counts, f1, fit, load, threshold


def evidence(mapping, answers, names):
    ids = json.loads(mapping.read_text())
    with answers.open() as f:
        records = list(csv.reader(f))
    assert len(records) == len(ids) == 256
    index = {s: i for i, s in enumerate(names)}
    votes = np.full(len(names), np.nan)
    weights = np.zeros(len(names))
    for uid, answer, p in records:
        p = float(p)
        assert 0 <= p <= 100
        assert answer == ("N" if p > 50 else "Y" if p < 50 else "?")
        i = index[ids[uid]["sample_id"]]
        assert np.isnan(votes[i])
        votes[i] = p / 100
        weights[i] = ids[uid]["weight"]
    return votes, weights


def metrics(y, pred, groups):
    outcomes = counts(y, pred, groups)
    tp, fp, fn = outcomes.sum(0)
    return {"TP": tp, "FP": fp, "FN": fn, "F1": f1([tp, fp, fn])}


def compare(data, mapping, answers):
    y, folds, groups, features = load(data)
    names = [json.loads(line)["sample_id"] for line in data.read_text().splitlines()]
    votes, weights = evidence(mapping, answers, names)
    seen = weights > 0
    score = features[:, 0]
    fixed = score > 0
    reader = np.where(votes == 0.5, fixed, votes > 0.5)
    direct = {
        "uncertain": int((votes == 0.5).sum()),
        "count": int(seen.sum()),
        "defects": int(y[seen].sum()),
        "reader_corrects_fixed": int((seen & (reader == y) & (fixed != y)).sum()),
        "fixed_corrects_reader": int((seen & (fixed == y) & (reader != y)).sum()),
        "fixed": metrics(y[seen], fixed[seen], groups[seen]),
        "reader": metrics(y[seen], reader[seen], groups[seen]),
        "both_incorrect": int((seen & (fixed != y) & (reader != y)).sum()),
    }
    preds, aps = {"fixed": fixed}, {}
    halves = folds // 2
    for name, labels in [("human", y), ("specialist", fixed), ("reader", reader)]:
        for method in ("threshold", "head"):
            key = name + "_" + method
            trial = np.zeros_like(y)
            ap = []
            for h in range(2):
                ix = np.flatnonzero(seen & (halves == h))
                assert len(ix) == 128
                value = (
                    score
                    if method == "threshold"
                    else fit(features, labels[ix], ix, weights[ix])
                )
                cut = threshold(value[ix], labels[ix], weights[ix])
                test = halves != h
                trial[test] = value[test] > cut
                ap.append(average_precision_score(y[test], value[test]))
            preds[key] = trial
            aps[key] = np.mean(ap)
    table = {}
    n_groups = int(groups.max()) + 1
    draw = np.random.default_rng(927).multinomial(
        n_groups, np.ones(n_groups) / n_groups, 2000
    )
    boots = {}
    for name, p in preds.items():
        table[name] = metrics(y, p, groups)
        if name in aps:
            table[name]["AP"] = aps[name]
        boots[name] = f1(draw @ counts(y, p, groups))
    for arm in preds:
        table[arm]["ci_vs_fixed"] = np.percentile(
            boots[arm] - boots["fixed"], [2.5, 97.5]
        ).tolist()
    diffs = {}
    for method in ("threshold", "head"):
        diffs[method] = np.percentile(
            boots["human_" + method] - boots["reader_" + method], [2.5, 97.5]
        ).tolist()
    return {"direct": direct, "learning": table, "ci_human_minus_reader": diffs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("answers", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.data, args.mapping, args.answers), indent=2))
