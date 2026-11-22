"""Compare equal-budget material annotation strategies using prepared study data."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import analyze
import numpy as np

BUDGETS = (512, 2048)
SEED = 20261309


def agreement(kernels, triples):
    """Signed vote of the six frozen similarity measures, independent of response order up to sign."""
    ref, first, second = triples.T
    result = np.zeros(len(ref), np.int8)
    for k in kernels:
        result += np.sign(k[ref, first] - k[ref, second]).astype(np.int8)
    return result


def triplet_keys(triples):
    # Both datasets have at most 600 images. Ignore the order of alternatives.
    ref, first, second = triples.T
    return (ref * 600 + np.minimum(first, second)) * 600 + np.maximum(first, second)


def priority(levels, rng):
    """Sample without replacement, exhausting the highest-priority stratum first."""
    remaining = max(BUDGETS)
    selected = []
    for indices in levels:
        ids = rng.choice(indices, min(remaining, len(indices)), replace=False)
        selected.append(ids)
        remaining -= len(ids)
        if remaining == 0:
            return np.concatenate(selected)
    raise ValueError("Too few eligible candidates")


def draw(pool, check, keys, level, legacy_rng, rng, unique):
    # Preserve analyze.learning_predictions' RNG advances so random
    # samples are exactly paired with those from the original experiment.
    regular = legacy_rng.choice(pool, max(analyze.BUDGETS), replace=False)
    legacy_rng.choice([-1.0, 1.0], 512)
    if check:
        legacy_rng.choice(check["category"], max(BUDGETS), replace=False)
    if unique:
        shuffled = rng.permutation(pool)
        _, first = np.unique(keys[shuffled], return_index=True)
        pool = shuffled[first]
        regular = rng.choice(pool, max(BUDGETS), replace=False)
    levels = [pool[level[pool] == i] for i in range(len(analyze.FEATURES) + 1)]
    disputed = priority(levels, rng)
    unanimous = priority(levels[::-1], rng)
    if check:
        strict = rng.choice(check["consensus"], max(BUDGETS), replace=False)
    for size in BUDGETS:
        half = regular[: size // 2]
        extra = disputed[~np.isin(disputed, half)][: size - len(half)]
        yield size, "random", regular[:size]
        yield size, "disagreement", disputed[:size]
        yield size, "consensus", unanimous[:size]
        yield size, "half", np.concatenate([half, extra])
        yield size, "automatic consensus", unanimous[:size]
        if check:
            yield size, "category consensus", strict[:size]


def interval(gain, count):
    # Delete all votes containing each material, matching analyze.summarize.
    # Every vote contributes to three entries, one per material.
    estimate = 100 * gain.sum() / count.sum()
    active = count > 0
    deletions = (
        100 * (gain.sum() / 3 - gain[active]) / (count.sum() / 3 - count[active])
    )
    width = 1.96 * deletions.std() * np.sqrt(active.sum() - 1)
    return f"{estimate:+.3f} [{estimate - width:+.3f}, {estimate + width:+.3f}]"


def compare(study, name, unique=False):
    photos = name == "stuff"
    folds = 4 if photos else 3
    raw = analyze.kernels(study, name)
    names, labels = np.unique(study[name + "_names"], return_inverse=True)
    if photos:
        triples = study["stuff_votes"]
    else:
        triples = np.concatenate(
            [
                analyze.expand_votes(analyze.unambiguous(study[k]))
                for k in ("train", "test")
            ]
        )
    ref, first, second = labels[triples].T
    distinct = (ref != first) & (ref != second) & (first != second)
    category = (ref == first) ^ (ref == second)
    signed = agreement(raw, triples)
    level = np.abs(signed)
    # Exactly one reference category match. Every frozen model favors it.
    strict = category & (level == len(raw)) & ((ref == first) == (signed > 0))
    keys = triplet_keys(triples)
    n = len(names)
    totals = defaultdict(lambda: np.zeros(n))
    detail = defaultdict(list)
    count = np.zeros(n)
    for seed in analyze.SEEDS:
        legacy_rng = np.random.default_rng(seed)
        fold = np.empty(n, dtype=int)
        fold[legacy_rng.permutation(n)] = np.arange(n) % folds
        groups = fold[labels[triples]]
        for f in range(folds):
            held = fold[labels] == f
            kernels, z = analyze.representation(raw, ~held)
            test_kernels, test_z = kernels[:, held][:, :, held], z[held]
            train = (groups != f).all(axis=1)
            pool = np.flatnonzero(train & distinct)
            test = triples[(groups == f).all(axis=1) & distinct]
            local = (held.cumsum() - 1)[test]
            materials = labels[test].ravel()
            count += np.bincount(materials, minlength=n)
            check = {}
            if photos:
                check = {
                    "category": np.flatnonzero(train & category),
                    "consensus": np.flatnonzero(train & strict),
                }
            for repeat in range(analyze.REPEATS):
                rng = np.random.default_rng([SEED, seed, f, repeat])
                for size, policy, ids in draw(
                    pool, check, keys, level, legacy_rng, rng, unique
                ):
                    assert np.unique(ids).size == size
                    target = (
                        np.sign(signed[ids]).astype(float)
                        if policy == "automatic consensus"
                        else None
                    )
                    x = analyze.design(kernels, z, triples[ids])
                    margin = analyze.predict(x, test_kernels, test_z, local, target)
                    credits = np.repeat(analyze.credit(margin), 3)
                    totals[size, policy] += (
                        np.bincount(materials, weights=credits, minlength=n)
                        / analyze.REPEATS
                    )
                    detail[size, policy].append(
                        [
                            len(np.unique(keys[ids])) / size,
                            (level[ids] == 0).mean(),
                        ]
                    )
    print(
        f"\n{name}, unique={unique}. Agreement, difference vs random in pp, percent unique and evenly split."
    )
    for (size, policy), value in totals.items():
        diff = value - totals[size, "random"]
        coverage, split = np.mean(detail[size, policy], axis=0) * 100
        print(
            f"{size} {policy:20} {100 * value.sum() / count.sum():.3f}%  {interval(diff, count)}  {coverage:.1f}% {split:.1f}%"
        )


def photo_trials(directory):
    people = {}
    batches = []
    for file in sorted(directory.glob("Batch_*_deidentified.csv")):
        with file.open(newline="") as f:
            for row in csv.DictReader(f):
                inputs = [
                    row["Answer." + key].split()
                    for key in ("ref", "t1", "t2", "RT", "nc")
                ]
                ref, a, b, rt, repeat = np.asarray(inputs, dtype=np.int32)
                first = np.array(row["Answer.question"].split()) == "t1"
                selected = np.where(first, a, b)
                other = np.where(first, b, a)
                person = people.setdefault(row["WorkerId"], len(people))
                batches.append(
                    np.column_stack(
                        [
                            ref - 1,
                            selected - 1,
                            other - 1,
                            rt,
                            repeat,
                            np.full(len(ref), person, dtype=np.int32),
                        ]
                    )
                )
    votes = np.concatenate(batches)
    assert len(votes) == 1870700
    return votes[:, :3], votes[:, 3], votes[:, 4].astype(bool), votes[:, 5]


def crowd_agreement(triples, people):
    key = triplet_keys(triples).astype(np.int64)
    # Each participant contributes at most one answer per repeated question.
    _, first = np.unique(key * (people.max() + 1) + people, return_index=True)
    _, group, total = np.unique(key[first], return_inverse=True, return_counts=True)
    a = np.bincount(group, weights=triples[first, 1] < triples[first, 2])
    b = total - a
    assert (total >= 2).all()
    # Remove each vote and predict it from the majority of the rest.
    accuracy = (a * analyze.credit(a - 1 - b) + b * analyze.credit(b - 1 - a)) / total
    return len(total), 100 * accuracy.mean()


def ease(study, directory):
    v, rt, repeated, people = photo_trials(directory)
    _, labels = np.unique(study["stuff_names"], return_inverse=True)
    ref, first, second = labels[v].T
    distinct = (ref != first) & (ref != second) & (first != second)
    check = (ref == first) ^ (ref == second)
    signed = agreement(analyze.kernels(study, "stuff"), v)
    unanimous = np.abs(signed) == len(analyze.FEATURES)
    groups = {
        "all distinct": distinct,
        "disagreement": distinct & (signed == 0),
        "consensus": distinct & unanimous,
        "category consensus": check & unanimous & ((ref == first) == (signed > 0)),
    }
    print(
        "\nNatural photos, unfiltered timing from ordinary trials and held-out majority agreement from repeat trials"
    )
    for name, mask in groups.items():
        ordinary = mask & ~repeated
        extra = mask & repeated
        n, agreement_pct = crowd_agreement(v[extra], people[extra])
        print(
            f"{name:20} n={ordinary.sum()}, median {np.median(rt[ordinary]):.0f} ms, "
            f"machine majority {100 * analyze.credit(signed[ordinary]).mean():.2f}%, "
            f"{n} repeat questions, human majority {agreement_pct:.2f}%"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    with np.load(directory / "study.npz", allow_pickle=False) as f:
        study = dict(f)
    compare(study, "stuff")
    compare(study, "lagunas")
    compare(study, "lagunas", unique=True)
    ease(study, directory)


if __name__ == "__main__":
    main()
