"""Measure post-practice control detection and forecast outcomes on unseen participants."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import sources
from scipy.stats import binomtest

PENALTY = 100
DRAWS = 20


def fraction(events):
    n = len(events)
    k = int(np.sum(events))
    low, high = binomtest(k, n).proportion_ci(method="wilson")
    return f"{k}/{n}, {100 * k / n:.2f}% [{100 * low:.2f}, {100 * high:.2f}]"


def first_catch(title, groups):
    main, first, screened, before = [], [], [], []
    for trials in groups:
        completed = next(row for row in trials if not row.timeout)
        main.append(completed.correct)
        before.append(sum(row.timeout for row in trials if row.index < completed.index))
        catches = [r.correct for r in trials if r.catch]
        if catches:
            first.append(catches[0])
            if np.mean(catches) >= 0.6:
                screened.append(catches[0])
    print(title)
    print("  First completed main trial regardless of gain", fraction(main))
    print("  First completed high-control catch", fraction(first))
    print("  First catch after applying ≥60% catch filter", fraction(screened))
    if sum(before):
        print(
            "  Timeouts before first completed main trial",
            sum(before),
            "across",
            np.count_nonzero(before),
            "people",
        )


def first_at_gain(person, gain):
    _, idx = np.unique(np.column_stack([person, gain]), axis=0, return_index=True)
    mask = np.zeros(len(person), bool)
    mask[idx] = True
    return mask


def describe(data):
    keep = first_at_gain(data.person, data.gain)
    print("Three-dot task, first recorded test response per gain")
    for gain in np.unique(data.gain):
        chosen = (data.gain == gain) & keep
        print(
            gain,
            fraction(data.correct[chosen]),
            "median seconds",
            np.median(data.time[chosen]),
        )
    print("Fraction of all trials at 10 s", np.mean(data.time == 10))


def examples(data, later):
    eligible = np.isfinite(data.actual).all(axis=1)
    if not later:
        feature = row = np.flatnonzero(eligible)
    else:
        feature = []
        row = []
        for person in np.unique(data.person):
            mine = data.person == person
            first = np.flatnonzero(mine & (data.gain == 1))[0]
            if not eligible[first] or not data.correct[first]:
                continue
            future = (
                mine
                & (data.trial > data.trial[first])
                & np.isin(data.gain, [0.4, 0.5, 0.6])
            )
            ids = np.flatnonzero(future)
            row.extend(ids)
            feature.extend([first] * len(ids))
    gain = data.gain[row]
    levels = (gain[:, None] == np.unique(gain)).astype(float)
    predictors = {
        "gain": levels,
        "activity": np.column_stack([levels, data.actual[feature, :3]]),
        "motion": np.column_stack([levels, data.actual[feature]]),
        "shuffled": np.column_stack([levels, data.shuffled[feature]]),
    }
    return predictors, data.person[row], gain, data.correct[row]


def forecast(x, y, prior, train, test):
    """Fit a ridge correction to the simple linear gain prior."""
    m = x[train].mean(axis=0)
    sd = np.maximum(x[train].std(axis=0), 0.05)

    def standard(values):
        return np.column_stack(
            [np.ones(len(values)), np.clip((values - m) / sd, -3, 3)]
        )

    design = standard(x[train])
    gram = design.T @ design + PENALTY * np.eye(design.shape[1])
    coef = np.linalg.solve(gram, design.T @ (y[train] - prior[train]))
    return np.clip(prior[test] + standard(x[test]) @ coef, 0, 1)


def interval(change):
    samples = np.random.default_rng(20261344).choice(change, (10000, len(change)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return f"{change.mean():+.5f} [{low:+.5f}, {high:+.5f}]"


def budget(data, later):
    predictors, ids, gain, y = examples(data, later)
    prior = 1 / 3 + 2 / 3 * gain
    first = first_at_gain(ids, gain)
    people = np.unique(ids)
    print(
        "Post-pass" if later else "Within trial",
        len(people),
        "participants,",
        len(y),
        "outcomes",
    )
    losses = defaultdict(lambda: np.zeros(ids.max() + 1))
    counts = defaultdict(list)
    rng = np.random.default_rng(sources.SEED)
    people = rng.permutation(people)
    for fold in np.array_split(people, 5):
        test = np.isin(ids, fold)
        count = np.bincount(ids[test], minlength=ids.max() + 1)
        pool = np.setdiff1d(people, fold)
        for _ in range(DRAWS):
            chosen = rng.permutation(pool)
            for size in (5, 10, 20):
                group = np.isin(ids, chosen[:size])
                for mode, mask in [("one per gain", group & first), ("all", group)]:
                    counts[mode, size].append(int(mask.sum()))
                    for name, x in predictors.items():
                        p = forecast(x, y, prior, mask, test)
                        error = np.bincount(
                            ids[test], weights=(p - y[test]) ** 2, minlength=len(count)
                        )
                        losses[mode, size, name] += error / np.maximum(count, 1) / DRAWS
    for (mode, size), examples_per_fit in counts.items():
        print(mode, size, "people, mean training outcomes", np.mean(examples_per_fit))
        results = {name: losses[mode, size, name][people] for name in predictors}
        for name, x in results.items():
            print(f"  {name:10} Brier {x.mean():.5f}")
        for comparator in ["gain", "activity", "shuffled"]:
            print(
                "  motion minus",
                comparator,
                interval(results["motion"] - results[comparator]),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Read verified inputs from a local directory for offline use",
    )
    root = parser.parse_args().source_dir
    first_catch("MTurk 4 s", sources.adults(root, 1))
    first_catch("MTurk 2.5 s", sources.adults(root, 2))
    first_catch("Prolific replication, duration uncertain", sources.replication(root))
    data = sources.gestures(root)
    describe(data)
    for later in (False, True):
        budget(data, later)


if __name__ == "__main__":
    main()
