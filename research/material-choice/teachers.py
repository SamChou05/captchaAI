"""Compare students trained using human and blinded Codex material judgments."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import solve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import FEATURES, credit, design, kernels, load_study, representation

FROZEN = ("dino", "resnet")


def vote_counts(study):
    counts = defaultdict(lambda: [0, 0])
    for ref, a, b, x, y in np.vstack((study["train"], study["test"])):
        if len({ref, a, b}) != 3 or {ref, a, b} & {17, 18}:
            continue
        if a > b:
            a, b, x, y = b, a, y, x
        count = counts[ref, a, b]
        count[0] += x
        count[1] += y
    return counts


def panel(counts):
    """Reproduce the sample and option randomization prior to reading model forecasts."""
    rng = np.random.default_rng(16131)
    fold = np.full(100, -1)
    fold[rng.permutation(np.setdiff1d(np.arange(100), [17, 18]))] = np.arange(98) % 3
    with (HERE / "teacher-votes.csv").open() as f:
        responses = list(csv.DictReader(f))
    assert len(responses) == 768
    guesses = {}
    for group in range(3):
        pool = sorted(
            t
            for t, c in counts.items()
            if sum(c) >= 4 and all(fold[i] == group for i in t)
        )
        for index in rng.choice(len(pool), 256, replace=False):
            triplet = pool[index]
            ref, a, b = triplet
            flip = rng.integers(2)
            left, right = (b, a) if flip else (a, b)
            row = responses[len(guesses)]
            assert (group, ref, left, right) == tuple(
                int(row[k]) for k in ("fold", "reference", "left", "right")
            )
            p = int(row["pct_left"]) / 100
            assert 0 <= p <= 1 and triplet not in guesses
            guesses[triplet] = 1 - p if flip else p
    return fold, guesses


def labels(triples, counts, teacher, rng):
    x, y = np.array([counts[tuple(t)] for t in triples]).T
    p = 2 * np.array([teacher[tuple(t)] for t in triples]) - 1
    one = 2 * rng.hypergeometric(x[:, None], y[:, None], 1, size=(len(x), 100)) - 1
    four = rng.hypergeometric(x[:, None], y[:, None], 4, size=(len(x), 100)) / 2 - 1
    return {
        "model_soft": p[:, None],
        "model_hard": np.sign(p[:, None]),
        "one_human": one,
        "four_humans": four,
        "mix_model_and_four": (p[:, None] + four) / 2,
    }


def student(raw, fold, held, counts, teacher, rng, *, names=FEATURES, recipe=FROZEN):
    train = np.array([t for t in teacher if all(fold[i] != held for i in t)])
    test = np.array([t for t in counts if all(fold[i] == held for i in t)])
    assert not set(train.flat) & set(test.flat)
    seen = (fold != -1) & (fold != held)
    k, z = representation(raw, seen, names)
    inputs = design(k, z, train)
    features = design(k, z, test)
    baseline = [names.index(name) for name in recipe]
    logits = features[:, baseline].mean(axis=1)
    scores = {"frozen": credit(logits)}
    # All arms have identical regularization and training questions. Apply the
    # ridge projection once, then vary only the label vector.
    ridge = inputs.T @ inputs + 10 * np.eye(inputs.shape[1])
    projection = features @ solve(ridge, inputs.T, assume_a="pos")
    for name, values in labels(train, counts, teacher, rng).items():
        scores[name] = credit(projection @ values).mean(axis=1)
    votes = np.array([counts[tuple(t)] for t in test])
    hits = {name: p * votes[:, 0] + (1 - p) * votes[:, 1] for name, p in scores.items()}
    return test, votes.sum(axis=1), hits


def metric(votes, hits):
    return {name: 100 * v.sum() / votes.sum() for name, v in hits.items()}


def difference(triples, votes, delta):
    estimate = 100 * delta.sum() / votes.sum()
    deleted = []
    for material in np.unique(triples):
        keep = (triples != material).all(axis=1)
        deleted.append(100 * delta[keep].sum() / votes[keep].sum())
    se = np.std(deleted) * np.sqrt(len(deleted) - 1)
    return {"pp": estimate, "interval": [estimate - 1.96 * se, estimate + 1.96 * se]}


def direct(counts, teacher):
    votes = np.array([counts[t] for t in teacher])
    x, y = votes.T
    p = np.array(list(teacher.values()))
    side = credit(p - 0.5)
    model_hits = side * x + (1 - side) * y
    other_hits = (x * (x - 1) + y * (y - 1)) / (x + y - 1)
    other_majority = x * credit(x - 1 - y) + y * credit(y - 1 - x)
    return {
        "questions": len(x),
        "votes": int(votes.sum()),
        "agreement_pct": metric(
            x + y,
            {
                "model": model_hits,
                "other_person": other_hits,
                "majority_of_others": other_majority,
            },
        ),
    }


def collect(raw, fold, counts, teacher, *, names=FEATURES, recipe=FROZEN):
    rng = np.random.default_rng(2026)
    groups = [
        student(raw, fold, i, counts, teacher, rng, names=names, recipe=recipe)
        for i in range(3)
    ]
    triples = np.vstack([g[0] for g in groups])
    votes = np.concatenate([g[1] for g in groups])
    hits = {name: np.concatenate([g[2][name] for g in groups]) for name in groups[0][2]}
    return groups, triples, votes, hits


def sensitivity(raw, fold, counts, teacher):
    # Redistributing the materials reduces the number of usable teacher labels.
    result = []
    for seed in range(505, 510):
        assignment = fold.copy()
        assignment[fold >= 0] = np.random.default_rng(seed).permutation(fold[fold >= 0])
        sizes = [
            sum(all(assignment[j] != i for j in t) for t in teacher) for i in range(3)
        ]
        _, _, n, hits = collect(raw, assignment, counts, teacher)
        result.append(
            {"seed": seed, "train_counts": sizes, "agreement_pct": metric(n, hits)}
        )
    return result


def summarize(study):
    counts = vote_counts(study)
    fold, teacher = panel(counts)
    raw = kernels(study, "lagunas")
    groups, triples, votes, hits = collect(raw, fold, counts, teacher)
    assert len(triples) == 2541 and votes.sum() == 10272
    contrasts = {}
    for a, b in [
        ("four_humans", "model_soft"),
        ("four_humans", "model_hard"),
        ("one_human", "model_hard"),
        ("mix_model_and_four", "model_soft"),
        ("four_humans", "frozen"),
        ("model_soft", "frozen"),
    ]:
        contrasts[a + " minus " + b] = difference(triples, votes, hits[a] - hits[b])
    keep = np.array([tuple(t) in teacher for t in triples])
    options = triples[keep]
    scores = np.array([teacher[tuple(t)] for t in options])
    source_votes = np.array([counts[tuple(t)] for t in options])
    direct_hits = (
        credit(scores - 0.5) * source_votes[:, 0]
        + credit(0.5 - scores) * source_votes[:, 1]
    )
    matched = {name: v[keep] for name, v in hits.items()}
    matched["direct_model"] = direct_hits
    return {
        "agreement_pct": metric(votes, hits),
        "by_fold_pct": [metric(g[1], g[2]) for g in groups],
        "differences_pp": contrasts,
        "direct_teacher": direct(counts, teacher),
        "student_vs_direct_on_768": metric(votes[keep], matched),
        "four_vs_direct_on_768": difference(
            options, votes[keep], matched["four_humans"] - direct_hits
        ),
        "other_partitions": sensitivity(raw, fold, counts, teacher),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(load_study(__doc__)), indent=2, allow_nan=False))
