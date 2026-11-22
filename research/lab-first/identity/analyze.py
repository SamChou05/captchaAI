"""Test the value of human resemblance judgments in selecting and ranking edits."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from prior import (
    choose,
    features,
    fraction,
    panel,
    prediction_accuracy,
    ridge,
    stats,
)


def fileid(source, model):
    return hashlib.sha256((source + ":" + model).encode()).hexdigest()[:16]


def load(path, stage):
    with np.load(path) as arrays:
        ix = arrays["batch"] <= stage
        data = {
            k: arrays[k][ix] for k in ("ids", "batch", "counts", "photos", "models")
        }
        data["names"] = arrays["names"]
        values = dict(zip(arrays["feature_codes"], arrays["x"]))
    for j, key in enumerate(("a", "b")):
        data[key] = np.array(
            [values[fileid(p, m[j])] for p, m in zip(data["photos"], data["models"])]
        )
    data["train"] = data["batch"] < stage
    assert not set(data["photos"][data["train"]]) & set(data["photos"][~data["train"]])
    return data


def reader(d):
    with (ROOT / "readers.csv").open() as f:
        choices = {int(r["row"]): r for r in csv.DictReader(f)}
    assert len(choices) == 128
    synthetic = []
    random = []
    for i in d["ids"]:
        if i not in choices:
            synthetic.append(np.nan)
            random.append(False)
        else:
            r = choices[i]
            synthetic.append(float((r["choice"] == "A") != bool(int(r["flipped"]))))
            random.append(r["cohort"] == "random")
    return np.array(synthetic), np.array(random)


def score_reader(d, prior, teacher):
    vote, rand = reader(d)
    gold = fraction(d)
    n = d["counts"].sum(1)
    human = (gold * (gold * n - 1) + (1 - gold) * ((1 - gold) * n - 1)) / (n - 1)
    out = {}
    for batch in (0, 1):
        available = np.isfinite(vote) & (d["batch"] == batch)
        for name, take in [
            ("all", available),
            ("random", available & rand),
            ("disagreement", available & ~rand),
        ]:
            decisive = take & (gold != 0.5)
            report = {
                "pairs": int(take.sum()),
                "decisive": int(decisive.sum()),
                "human_heldout_agreement": float(human[take].mean()),
            }
            for mode, pred in [("vision", vote), ("prior", prior), ("blend", teacher)]:
                report[mode] = {
                    "matched_majority": float(
                        prediction_accuracy(gold[decisive] > 0.5, pred[decisive]).sum()
                    ),
                    "heldout_ballot_agreement": float(
                        prediction_accuracy(gold[take], pred[take]).mean()
                    ),
                }
            out[f"{batch}_{name}"] = report
    return out


def exceptions(d, prior, test):
    n = d["counts"].sum(1)
    use = test & (n > 5)
    x = n[use]
    a = d["counts"][use, 0]
    opposed = np.where(prior[use] > 0.5, x - a, a)
    prob = hypergeom.pmf(5, x, opposed, 5)
    heldout = (opposed - 5) / (x - 5)
    return {
        "n": int(use.sum()),
        "expected_anchor_count": float(prob.sum()),
        "human_hits": stats(heldout, d["photos"][use], prob),
    }


def training(d, teacher, penalty):
    rng = np.random.default_rng(983)
    pool = np.flatnonzero(d["train"])
    test = ~d["train"]
    gold = fraction(d)
    q = gold[test]
    groups = d["photos"][test]
    _, sets = features(d)
    model, _ = reader(d)
    matched = np.flatnonzero(np.isfinite(model) & d["train"])
    primary = prediction_accuracy(q, teacher[test])
    results = {}
    for source, budget in [
        ("random", 128),
        ("random", 512),
        ("random", 2048),
        ("matched", len(matched)),
    ]:
        predictions = {}
        for _ in range(200):
            ids = (
                matched
                if source == "matched"
                else rng.choice(pool, budget, replace=False)
            )
            a, b = d["counts"][ids].T
            train_labels = {
                "human_one": rng.binomial(1, gold[ids]),
                "human_three": rng.hypergeometric(a, b, 3) / 3,
                "human_all": gold[ids],
                "specialist": teacher[ids],
            }
            if source == "matched":
                train_labels["vision"] = model[ids]
            values = np.stack(list(train_labels.values()), axis=1)
            for name in ["compact", "combo"]:
                x = sets[name]
                scores = ridge(x[ids], values, x[test], penalty=penalty)
                correct = prediction_accuracy(q[:, None], scores)
                for i, key in enumerate(train_labels):
                    predictions.setdefault(name + "_" + key, []).append(correct[:, i])
        means = {key: np.mean(vals, axis=0) for key, vals in predictions.items()}
        means["direct"] = primary
        metrics = {
            "agreement": {key: float(value.mean()) for key, value in means.items()},
            "difference": {},
        }
        for name in ("compact", "combo"):
            for condition in ("human_one", "human_three"):
                key = name + "_" + condition
                controls = ["direct", name + "_specialist"]
                if source == "matched":
                    controls.append(name + "_vision")
                for baseline in controls:
                    metrics["difference"][f"{key}_minus_{baseline}"] = stats(
                        means[key] - means[baseline], groups
                    )
        results[f"{source}_{budget}"] = metrics
    return results


def generator_exclusion(d, teacher):
    """Exclude both test editors from each preference fit."""
    train = d["train"]
    test = ~train
    y = fraction(d)
    x = features(d)[1]["compact"]
    pairs = np.sort(d["models"], axis=1)
    rng = np.random.default_rng(73077)
    score = np.zeros((len(y), 2))
    for pair in np.unique(pairs[test], axis=0):
        valid = test & np.all(pairs == pair, axis=1)
        pool = np.flatnonzero(train & ~np.isin(d["models"], pair).any(1))
        for _ in range(20):
            idx = rng.choice(pool, size=2048, replace=False)
            labs = np.stack([rng.binomial(1, y[idx]), teacher[idx]], axis=1)
            pred = ridge(x[idx], labs, x[valid], penalty=1000)
            score[valid] += prediction_accuracy(y[valid, None], pred) / 20
    zero = prediction_accuracy(y[test], teacher[test])
    group = d["photos"][test]
    return {
        "human": float(score[test, 0].mean()),
        "specialist": float(score[test, 1].mean()),
        "direct": float(zero.mean()),
        "vs_specialist": stats(score[test, 0] - score[test, 1], group),
        "vs_direct": stats(score[test, 0] - zero, group),
    }


def same_matchup_shuffle(d):
    """Distinguish learning editor reputation from learning image-specific judgments."""
    gold = fraction(d)
    pool = np.flatnonzero(d["train"])
    test = ~d["train"]
    models = d["models"]
    ordered = np.sort(models, axis=1)
    _, matchup = np.unique(ordered, axis=0, return_inverse=True)
    first = ordered[:, 0] == models[:, 0]
    _, sets = features(d)
    ids, full = sets["generator"], sets["combo"]
    rng = np.random.default_rng(3435)
    samples = []
    for _ in range(200):
        idx = rng.choice(pool, 2048, replace=False)
        ballot = rng.binomial(1, gold[idx])
        oriented = np.where(first[idx], ballot, 1 - ballot)
        # Each matchup retains its observed win count for either editor.
        grouping = matchup[idx]
        shuffled = oriented.copy()
        for duo in np.unique(grouping):
            subset = grouping == duo
            shuffled[subset] = rng.permutation(oriented[subset])
        permuted = np.where(first[idx], shuffled, 1 - shuffled)
        label = np.stack((ballot, permuted), axis=1)
        preds = ridge(full[idx], label, full[test], penalty=1000)
        names = ridge(ids[idx], ballot, ids[test], penalty=1000)
        preds = np.column_stack((preds, names))
        samples.append(prediction_accuracy(gold[test, None], preds))
    real, shuffle, names = np.mean(samples, axis=0).T
    groups = d["photos"][test]
    return {
        "real": float(real.mean()),
        "shuffle": float(shuffle.mean()),
        "names": float(names.mean()),
        "minus_shuffled": stats(real - shuffle, groups),
        "minus_names": stats(real - names, groups),
    }


def analyze(path, stage):
    d = load(path, stage)
    train = d["train"]
    test = ~train
    report, p, teacher = choose(d, train, test)
    report["people_votes"] = int(d["counts"][test].sum())
    report["models"] = len(np.unique(d["models"][test]))
    report["exceptions"] = exceptions(d, p, test)
    near = (abs(p - 0.5) <= 0.05) & test
    report["near_ties"] = {
        "count": int(near.sum()),
        "three": panel(d, p, 3, train, near),
    }
    if stage == 1:
        report["reader"] = score_reader(d, p, teacher)
    report["learning"] = training(d, teacher, penalty=10 if stage == 1 else 1000)
    if stage == 2:
        report["both_editors_excluded"] = generator_exclusion(d, teacher)
        report["within_matchup_shuffle"] = same_matchup_shuffle(d)
    return report


if __name__ == "__main__":
    data = ROOT / "inputs.npz"
    report = {"initial": analyze(data, 1), "replication": analyze(data, 2)}
    print(json.dumps(report, indent=2))
