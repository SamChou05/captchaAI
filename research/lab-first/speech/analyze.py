"""Compare human-labeled and automatic speech selectors on held-out scripts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 7862
NAMES = ("enjoyment", "usefulness", "complexity", "production", "scoreq", "utmos22")
ROOT = Path(__file__).resolve().parent


def one_hot(labels):
    return np.equal.outer(labels, np.unique(labels)).astype(float)


def standardize(scores, train):
    return (scores - scores[train].mean(0)) / scores[train].std(0)


def ridge(features, target, prediction_features, weight=None):
    # Unit penalty, unpenalized intercept. No hyperparameter selection.
    center = np.average(features, axis=0, weights=weight)
    mean = np.average(target, weights=weight)
    x = features - center
    xt = x.T if weight is None else x.T * weight
    penalty = np.eye(x.shape[1])
    beta = np.linalg.solve(xt @ x + penalty, xt @ (target - mean))
    return (prediction_features - center) @ beta + mean


def permutation(labels, strata, rng):
    result = labels.copy()
    for group in sorted(set(strata)):
        mask = strata == group
        result[mask] = rng.permutation(labels[mask])
    return result


def report(values, clusters, comparisons):
    # Point estimates and paired intervals conditional on fitted predictions.
    blocks, ids = np.unique(clusters, return_inverse=True)
    n = len(blocks)
    rng = np.random.default_rng(SEED + 2)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=5000)[:, ids]
    weights = counts / counts.sum(1, keepdims=True)

    def summary(a):
        lo, hi = np.quantile(weights @ a, [0.025, 0.975], axis=0)
        return dict(
            zip(
                ("selected_mos_above_random", "pair_agreement"),
                np.column_stack([a.mean(0), lo, hi]).tolist(),
            )
        )

    return {
        "scripts": len(ids),
        "blocks": n,
        "methods": {k: summary(v) for k, v in values.items()},
        "differences": {
            f"{a} - {b}": summary(values[a] - values[b]) for a, b in comparisons
        },
    }


def get_panels(ratings, rng):
    forms = defaultdict(list)
    for u in range(ratings.shape[1]):
        forms[tuple(np.flatnonzero(np.isfinite(ratings[:, u])))].append(u)
    for _ in range(10000):
        donor = np.zeros(ratings.shape[1], dtype=bool)
        for audience in forms.values():
            count = (len(audience) + rng.integers(2)) // 2
            donor[rng.permutation(audience)[:count]] = True
        if all(np.isfinite(ratings[:, s]).sum(1).min() >= 2 for s in [donor, ~donor]):
            return ratings[:, donor], np.nanmean(ratings[:, ~donor], axis=1)
    raise ValueError("No feasible panel split")


def ttsds(rows, seconds, scores):
    domain, model, line = np.array([r["clip"].split("/") for r in rows]).T
    source = np.array([f"{a}/{b}" for a, b in zip(domain, line)])
    family = np.array([s.split("_")[1] for s in line])
    groups = [np.flatnonzero(source == s) for s in np.unique(source)]
    groups = [g for g in groups if len(g) > 1]
    ratings = np.full((len(rows), 195), np.nan)
    for i, r in enumerate(rows):
        for u, v in r["ratings"].items():
            ratings[i, int(u)] = v
    short = seconds < 3
    metadata = np.column_stack([one_hot(domain), one_hot(model)])
    strata = np.array([f"{m}/{d}" for m, d in zip(model, domain)])
    folds = np.array_split(
        np.random.default_rng(SEED).permutation(np.unique(family)), 5
    )
    rng = np.random.default_rng(SEED + 1)
    shuffle = np.random.default_rng(SEED + 3)
    measured = defaultdict(list)
    for _ in range(20):
        pool, target = get_panels(ratings, rng)
        # Preserve the original draws, including the reserved second donor
        # used in the earlier multi-candidate cost comparison.
        y, second = np.array(
            [rng.choice(r[np.isfinite(r)], 2, replace=False) for r in pool]
        ).T
        predictions = defaultdict(lambda: np.full(len(rows), np.nan))
        predictions.update(zip(NAMES, scores.T))
        for fold in folds:
            test = np.flatnonzero(np.isin(family, fold))
            train = np.flatnonzero(~np.isin(family, fold))
            full = standardize(np.column_stack([scores, np.log(seconds)]), train)
            audio = np.delete(
                full, 5, axis=1
            )  # Original study predates UTMOS22 addition.
            x = np.column_stack([audio, metadata])
            few = train[short[train]]
            random = rng.choice(train, size=len(few), replace=False)
            shuffled = y.copy()
            shuffled[train] = permutation(y[train], strata[train], shuffle)
            for name, features, labels, indices in [
                ("human", x, y, train),
                ("pseudo", x, audio[:, 3], train),
                ("metadata", metadata, y, train),
                ("no_metadata", audio, y, train),
                ("shuffled", x, shuffled, train),
                ("short", x, y, few),
                ("random_small", x, y, random),
                ("one_per_candidate", np.column_stack([x, second]), y, train),
                ("updated", np.column_stack([full, metadata]), y, train),
            ]:
                predictions[name][test] = ridge(
                    features[indices], labels[indices], features[test]
                )
        for name, p in predictions.items():
            per_script = []
            for ids in groups:
                truth = target[ids]
                chosen = p[ids]
                i, j = np.triu_indices(len(ids), 1)
                rank = np.sign(truth[i] - truth[j]) * np.sign(chosen[i] - chosen[j])
                per_script.append(
                    [
                        truth[chosen == chosen.max()].mean() - truth.mean(),
                        (1 + rank.mean()) / 2,
                    ]
                )
            measured[name].append(per_script)
    values = {name: np.mean(v, axis=0) for name, v in measured.items()}
    comparisons = [
        ("human", b)
        for b in ["production", "pseudo", "metadata", "shuffled", "utmos22"]
    ]
    comparisons.extend(
        [
            ("short", "production"),
            ("short", "random_small"),
            ("updated", "utmos22"),
            ("one_per_candidate", "human"),
        ]
    )
    return report(values, [family[g[0]] for g in groups], comparisons)


def one_new_vote(x, counts, train, test):
    # Both predictors learn from the same historical donor pool. For each
    # possible donor rating, predict the mean of the remaining listeners.
    # Weights normalize the five possible ratings to one example per clip.
    scale = np.arange(1, 6)
    totals = counts @ scale
    n = counts.sum(1)
    frequencies = counts / n[:, None]
    base = ridge(x[train], (totals / n)[train], x[test]).reshape(-1, 2)
    repeated = np.repeat(x, 5, axis=0)
    with_vote = np.column_stack([repeated, np.tile(scale, len(x))])
    target = (totals[:, None] - scale) / (n[:, None] - 1)
    t = np.repeat(train, 5)
    updated = ridge(
        with_vote[t],
        target[train].ravel(),
        with_vote[np.repeat(test, 5)],
        frequencies[train].ravel(),
    ).reshape(-1, 2, 5)
    p = frequencies[test].reshape(-1, 2, 5)
    # Uniformly expose either candidate, integrate over all observed votes.
    left = (np.sign(updated[:, 0, :] - base[:, 1, None]) * p[:, 0, :]).sum(1)
    right = (np.sign(base[:, 0, None] - updated[:, 1, :]) * p[:, 1, :]).sum(1)
    second_wins = updated[:, 1, :] > base[:, 0, None]
    return np.sign(base[:, 0] - base[:, 1]), (left + right) / 2, second_wins


def somos(rows, seconds, scores):
    prompt = np.array([r["clip"].rsplit("_", 1)[0] for r in rows])
    assert np.array_equal(prompt[::2], prompt[1::2]) and len(np.unique(prompt)) == 262
    block = np.array([s.rsplit("_", 1)[0] for s in prompt])  # e.g. novel_2008
    model = np.array([r["model"] for r in rows])
    strata = np.array([f"{s.split('_')[0]}/{m}" for s, m in zip(prompt, model)])
    donors = np.array([r["donor"] for r in rows])
    targets = np.array([r["target"] for r in rows])
    cdf = np.cumsum(donors / donors.sum(1, keepdims=True), axis=1)
    mean = targets @ np.arange(1, 6) / targets.sum(1)
    gap = mean[::2] - mean[1::2]
    # Assign whole domain/year blocks to five folds by decreasing block size.
    folds = [[] for _ in range(5)]
    sizes = np.zeros(5, dtype=int)
    for b in sorted(np.unique(block), key=lambda k: -np.sum(block == k)):
        i = sizes.argmin()
        folds[i].append(b)
        sizes[i] += np.count_nonzero(block == b)
    decisions = defaultdict(lambda: np.zeros(len(gap)))
    second_wins = np.zeros((len(gap), 5), dtype=bool)
    decisions.update(zip(NAMES, np.sign(scores[::2] - scores[1::2]).T))
    donor_mean = donors @ np.arange(1, 6) / donors.sum(1)
    decisions["all_votes_on_test_clips"] = np.sign(donor_mean[::2] - donor_mean[1::2])
    rng = np.random.default_rng(SEED)
    labels_per_fold = []
    history_per_fold = []
    repetitions = 100
    for fold in folds:
        test = np.isin(block, fold)
        train = ~test
        held = test[::2]
        audio = standardize(np.column_stack([scores, np.log(seconds)]), train)
        meta = one_hot(model)
        x = np.column_stack([audio, meta])
        blend = audio[:, [3, 4, 5]].mean(axis=1)
        decisions["blend"][held] = np.sign(blend[::2] - blend[1::2])[held]
        incumbent, updated, second_wins[held] = one_new_vote(x, donors, train, test)
        decisions["incumbent"][held] = incumbent
        decisions["one_new_vote"][held] = updated
        first = np.flatnonzero(train)[::2]
        labels_per_fold.append(len(first))
        history_per_fold.append(int(donors[train].sum()))
        for _ in range(repetitions):
            # One random recording per training script, one random non-US vote.
            ids = first + rng.integers(2, size=len(first))
            y = 1 + (rng.random((len(first), 1)) > cdf[ids]).sum(axis=1)
            shuffled = permutation(y, strata[ids], rng)
            for name, features, target in [
                ("human", x, y),
                ("no_metadata", audio, y),
                ("metadata", meta, y),
                ("shuffled", x, shuffled),
                ("pseudo", x, blend[ids]),
                ("pseudo_utmos", x, audio[ids, 5]),
                ("binary", x, (y >= 4).astype(float)),
            ]:
                pred = ridge(features[ids], target, features[test])
                decisions[name][held] += np.sign(pred[::2] - pred[1::2]) / repetitions
    comparisons = [
        ("human", b)
        for b in (
            *NAMES,
            "blend",
            "pseudo",
            "pseudo_utmos",
            "shuffled",
            "metadata",
            "no_metadata",
            "binary",
        )
    ]
    comparisons.extend(
        [
            ("one_new_vote", "incumbent"),
            ("incumbent", "utmos22"),
            ("all_votes_on_test_clips", "utmos22"),
        ]
    )
    summary = {
        "examples": {},
        "training_votes": labels_per_fold,
        "incumbent_training_votes": history_per_fold,
        "clip_seconds_min_median_max": np.quantile(seconds, [0, 0.5, 1]).tolist(),
    }
    for key in ["novel_2010_0096", "broadcast_2010_0038"]:
        i = np.flatnonzero(prompt == key)
        pair = i[0] // 2
        summary["examples"][key] = {
            "seconds": seconds[i].tolist(),
            "target_mean": mean[i].tolist(),
            "incumbent_picks_first": bool(decisions["incumbent"][pair] > 0),
            "votes_for_second_clip": donors[i[1]].tolist(),
            "ratings_selecting_second": (
                np.flatnonzero(second_wins[pair]) + 1
            ).tolist(),
        }
    for scope, mask in [
        ("all", np.ones(len(gap), bool)),
        ("same_architecture", model[::2] == model[1::2]),
        ("combined_playback_under_3", seconds[::2] + seconds[1::2] < 3),
    ]:
        values = {}
        for name, direction in decisions.items():
            values[name] = np.column_stack(
                [direction * gap / 2, (1 + direction * np.sign(gap)) / 2]
            )[mask]
        summary[scope] = report(values, block[::2][mask], comparisons)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ttsds", "somos"])
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (ROOT / f"{args.dataset}.jsonl").read_text().splitlines()
    ]
    scores = np.array([r["scores"] for r in rows])
    seconds = np.array([r["seconds"] for r in rows])
    analyze = ttsds if args.dataset == "ttsds" else somos
    print(json.dumps(analyze(rows, seconds, scores), indent=2))
