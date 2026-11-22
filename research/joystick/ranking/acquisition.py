"""Check whether a blind, one-choice format preserves a preference signal."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnostics import stats
from rank import correct, feature_sets, label_scores, ridge

BASIC = [
    "left",
    "right",
    "camera_l",
    "camera_r",
    "forward",
    "backward",
    "camera_up",
    "camera_down",
]


def probe(data):
    # Only the sampling protocol uses requested actions. The observer sees
    # computed probabilities for the eight possible responses and picks one.
    tokens = data["tokens"]
    index = np.flatnonzero(np.isin(tokens, BASIC))
    prefix = data["actions"][:, 0, :4]
    target = prefix[:, 0]
    eligible = np.isin(target, index) & (prefix == target[:, None]).all(-1)
    probs = data["probs"][:, :, :4].mean(axis=2)[..., index]
    confidence = probs.max(-1)
    chosen = confidence.argmax(-1)
    action = index[probs.argmax(-1)]
    recovered = action[np.arange(len(target)), chosen] == target
    preference = np.sign(confidence[:, 0] - confidence[:, 1])
    # Prefer the left clip on an exact tie, consistent with argmax above.
    preference[preference == 0] = 1
    return (
        eligible,
        preference,
        recovered,
        confidence.max(-1),
        action == target[:, None],
    )


def sample(x, labels, pool, test, n):
    indices = np.flatnonzero(pool)
    rng = np.random.default_rng(428)
    out = []
    for _ in range(100):
        i = rng.choice(indices, n, replace=False)
        out.append(ridge(x[i], labels[i], x[test]))
    return np.array(out)


def analyze(data, y):
    eligible, votes, recovered, confidence, hits = probe(data)
    train = eligible & (data["split"] == "train")
    pop = eligible & (data["split"] == "test")
    test = pop & (y != 0)
    low = confidence <= np.quantile(confidence[train], 0.25)
    fs, f = feature_sets(data)
    groups = data["groups"][test]
    result = {}
    for name, mask in [
        ("train", train),
        ("test", pop),
        ("test_low_confidence", low & pop),
    ]:
        rated = mask & (y != 0)
        result[name] = {
            "n": int(mask.sum()),
            "direction_recovered": int(recovered[mask].sum()),
            "one_or_more_recovered": int(hits[mask].any(axis=1).sum()),
            "decisive_pairs": int(rated.sum()),
            "preference_correct": int((votes[rated] == y[rated]).sum()),
            "both_correct": int(((votes == y) & recovered & rated).sum()),
        }
    targets = np.column_stack((y, votes, np.sign(f["prob"])))
    for policy, mask in [
        ("uniform", train),
        ("low_confidence_quartile", train & low),
        ("chosen_movement_missed", train & ~recovered),
    ]:
        output = {"pool": int(mask.sum())}
        result[policy] = output
        for n in (8, 16, 64):
            if n > mask.sum():
                continue
            pred = sample(fs["compact"], targets, mask, test, n)
            scores = correct(pred, y[None, test, None]).mean(0)
            baseline = correct(f["prob"][test], y[test])
            output[n] = {
                "accuracy_pct": dict(
                    zip(
                        ["human_full", "blind_prefix_model", "command_full_model"],
                        100 * scores.mean(0),
                    )
                ),
                "human_minus_prefix_pp": stats(scores[:, 0] - scores[:, 1], groups),
                "human_minus_direct_full_pp": stats(scores[:, 0] - baseline, groups),
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("labels", type=Path)
    args = p.parse_args()
    data = dict(np.load(args.data))
    print(json.dumps(analyze(data, label_scores(args.labels, data["ids"])), indent=2))
