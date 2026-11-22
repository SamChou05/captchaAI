"""Conditional uncertainty and transfer checks for camera-consistency reranking."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import correct, feature_sets, label_scores, ridge


def stats(values, groups):
    unique, idx = np.unique(groups, return_inverse=True)
    k = len(unique)
    sums = np.bincount(idx, weights=values)
    counts = np.bincount(idx)
    draws = np.random.default_rng(9383).integers(k, size=(5000, k))
    boot = sums[draws].sum(-1) / counts[draws].sum(-1)
    return np.round(
        100 * np.r_[np.mean(values), np.quantile(boot, [0.025, 0.975])], 3
    ).tolist()


def compare(pred, truth, groups):
    select = truth != 0
    scores = {k: correct(v[:, select], truth[select]).mean(0) for k, v in pred.items()}
    important = "human_compact_64"
    return {
        k: stats(scores[important] - v, groups[select])
        for k, v in scores.items()
        if k != important
    }


def transfer(d, y):
    groups = d["groups"]
    models = d["models"]
    train = d["split"] == "train"
    test = (d["split"] == "test") & (y != 0)
    fs, feat = feature_sets(d)
    x = fs["summary"]
    pairs = np.sort(models, axis=1)
    rng = np.random.default_rng(62845)
    verdicts = np.zeros((len(y), 100))
    all_pool = np.zeros_like(verdicts)
    nmin = 760
    for pair in np.unique(pairs[test], axis=0):
        valid = np.all(pairs == pair, axis=1) & test
        train_pool = train & ~np.isin(models, pair).any(1)
        idx = np.where(train_pool)[0]
        nmin = min(nmin, len(idx))
        for i in range(100):
            selected = rng.choice(idx, size=64, replace=False)
            diff = ridge(x[selected], y[selected], x[valid])
            verdicts[valid, i] = correct(diff, y[valid])
            random = rng.choice(np.where(train)[0], size=64, replace=False)
            diff = ridge(x[random], y[random], x[valid])
            all_pool[valid, i] = correct(diff, y[valid])
    held = verdicts[test].mean(-1)
    auto = correct(feat["prob"][test], y[test])
    return {
        "min_pool": nmin,
        "n": int(test.sum()),
        "accepted": stats(held, groups[test]),
        "vs_auto": stats(held - auto, groups[test]),
        "vs_all": stats(held - all_pool[test].mean(-1), groups[test]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("report", type=Path)
    args = ap.parse_args()
    data = dict(np.load(args.data))
    labels = label_scores(args.labels, data["ids"])
    result = dict(np.load(args.report))
    y = result["y"]
    assert np.array_equal(labels[data["split"] == "test"], y)
    group = result["groups"]
    test = data["split"] == "test"
    decisive = y != 0
    if "blocks" in data:
        group = data["blocks"][test]
    names = [
        "human_compact_64",
        "auto_prob",
        "auto_logp",
        "auto_mixed_logp",
        "auto_gen_logp",
        "human_id_64",
        "human_summary_64",
        "synthetic_compact_64",
        "shuffle_compact_64",
    ]
    ps = {k: result[k] for k in names}
    report = {
        "resampling_groups": len(np.unique(group)),
        "human_compact_64_gain_pp": compare(ps, y, group),
        "human_summary_64_minus_auto_pp": stats(
            (
                correct(result["human_summary_64"], y).mean(0)
                - correct(result["auto_prob"], y).mean(0)
            )[decisive],
            group[decisive],
        ),
    }
    if "blocks" not in data:
        report["generator_exclusion"] = transfer(data, labels)
    starts = data["actions"][test, 0, :4]
    single = np.isin(
        data["tokens"][starts[:, 0]],
        [
            "left",
            "right",
            "forward",
            "backward",
            "camera_l",
            "camera_r",
            "camera_up",
            "camera_down",
        ],
    )
    single &= (starts == starts[:, 0, None]).all(-1)
    guesses = data["probs"][test, :, :4].mean(2).argmax(-1)
    recovered = (guesses == starts[:, 0, None]).sum(-1)
    cases = {
        "single_prefix_at_least_one_error": single & (recovered < 2),
        "single_prefix_both_correct": single & (recovered == 2),
        "auto_disagree": np.sign(result["auto_prob"][0])
        != np.sign(result["auto_gen_prob"][0]),
    }
    for s in np.unique(result["families"]):
        cases[s] = result["families"] == s
    for k, mask in cases.items():
        s = mask & (y != 0)
        report[k] = {
            "n": int(s.sum()),
            "scores": {
                name: round(100 * correct(p[:, s], y[s]).mean(), 3)
                for name, p in ps.items()
            },
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
