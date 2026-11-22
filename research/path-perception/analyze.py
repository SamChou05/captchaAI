"""Compare visual endpoint choices and human difficulty calibration on MIT mazes."""

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SEED = 20261325
SIDES = "LRTB"


def people(seed):
    ids = np.random.default_rng(seed).permutation(14)
    return ids[:7], ids[7:]


def observed(mean):
    """Mean of available observations along the last axis, retaining missing slots."""
    n = np.isfinite(mean).sum(axis=-1)
    return np.divide(
        np.nansum(mean, axis=-1), n, out=np.full(n.shape, np.nan), where=n > 0
    )


def fast(data):
    return data["accuracy"] * (data["duration"] <= 3)


def packet(data):
    pilot, _ = people(SEED)
    names = data["ids"]
    times = data["duration"][:, pilot]
    eligible = np.isfinite(times).any(axis=-1).sum(axis=-1) >= 4
    # Equal weight per person and item. Use milliseconds for the
    # original tie-break on mean recording length.
    ms = observed(observed(np.rint(times * 1000)))
    hit = observed(observed(data["accuracy"][:, pilot]))
    within = observed(observed(fast(data)[:, pilot]))
    rng = np.random.default_rng(SEED + 1)
    picked = []
    for edge in SIDES:
        idx = np.flatnonzero(eligible & (data["edges"] == edge))
        order = idx[np.lexsort((names[idx], ms[idx], -hit[idx], -within[idx]))]
        picked.extend((i, "pilot") for i in order[:8])
        picked.extend((i, "control") for i in rng.choice(order[8:], 4, replace=False))
    rng.shuffle(picked)
    return picked


def descriptive(data, selected, persons):
    sample = np.ix_(selected, persons)
    raw = data["duration"][sample]

    def outcome(a):
        return 100 * np.nanmean(observed(observed(a[sample])))

    return (
        len(selected),
        np.isfinite(raw).sum(),
        np.nanmedian(raw),
        outcome(data["accuracy"]),
        outcome(fast(data)),
        outcome(data["prior_accuracy"]),
        np.nanmedian(data["error"][sample]),
    )


def score_packet(data):
    picked = packet(data)
    with (ROOT / "choices.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(picked) == 48
    for j, ((i, arm), row) in enumerate(zip(picked, rows), 1):
        assert (
            int(row["maze"]) == data["ids"][i]
            and row["arm"] == arm
            and row["question"] == f"J{j:03}"
        )
        assert row["choice"] in SIDES
    _, held = people(SEED)
    print(
        "Held-out people: mazes, recordings, median trace s, edge %, edge & ≤3 s %, edge % 100 ms before end, median error in cells"
    )
    for mode in ("pilot", "control"):
        idx = [i for i, arm in picked if arm == mode]
        hits = sum(
            row["choice"] == data["edges"][i]
            for (i, arm), row in zip(picked, rows)
            if arm == mode
        )
        print(
            mode, np.round(descriptive(data, idx, held), 3), f"Codex {hits}/{len(idx)}"
        )
    print("All participants, geometry strata")
    turns = data["geometry"][:, 1]
    for low, high in [(1, 3), (4, 5), (6, 7), (8, 12), (1, 12)]:
        idx = np.where((turns >= low) & (turns <= high))[0]
        print(f"{low}–{high} turns", np.round(descriptive(data, idx, np.arange(14)), 3))
    corner = data["geometry"][:, 2] <= 2
    for tag, mask in [
        ("within 2 cells of corner", corner),
        ("farther from corner", ~corner),
    ]:
        print(tag, np.round(descriptive(data, np.flatnonzero(mask), np.arange(14)), 3))
    with (ROOT / "classic_choices.csv").open() as f:
        extra = list(csv.DictReader(f))
    for name in ("Jolicoeur", "Houtkamp", "Semizer"):
        subset = [r for r in extra if r["source"] == name]
        print(name, sum(r["key"] == r["choice"] for r in subset), "/", len(subset))


def pilot_moments(p):
    """Estimate mean and cross-person product for a random observation per person."""
    n = np.isfinite(p).sum(axis=1)
    totals = np.nansum(p, axis=1)
    return totals / n, (totals**2 - np.nansum(p * p, axis=1)) / (n * (n - 1))


def vote_counts(p, k):
    """Distribution of k correct votes from distinct people choosing one recording each."""
    n = len(p)
    mass = np.zeros((n, k + 1, k + 1))
    mass[:, 0, 0] = 1
    for col in p.T:
        active = np.isfinite(col)
        yes = np.nan_to_num(col)[:, None]
        no = active[:, None] - yes
        # Track weighted number of subsets by size and success count.
        for size in range(k, 0, -1):
            prev = mass[:, size - 1, :size]
            mass[:, size, :size] += no * prev
            mass[:, size, 1 : size + 1] += yes * prev
    last = mass[:, k]
    return last / last.sum(axis=1, keepdims=True)


def fit(x, m, q, fold, k):
    """Five-fold ridge fit. Targets and pilot votes in the normal equations are person-disjoint."""
    result = np.empty((len(m), k + 1))
    penalty = 1
    for section in np.unique(fold):
        keep = fold != section
        z = (x - x[keep].mean(axis=0)) / np.maximum(0.01, x[keep].std(axis=0))
        z = np.column_stack([np.ones(len(z)), z])
        xx = z[keep]
        gram = xx.T @ xx
        rhs = xx.T @ m[keep]
        if k:
            # For an average of k votes, E[sample^2]=(m+(k-1)q)/k.
            # With a distinct target person E[sample*target]=q.
            length = len(rhs)
            gram = np.pad(gram, ((0, 1), (0, 1)))
            gram[:length, -1] = rhs
            gram[-1, :length] = rhs
            gram[-1, -1] = ((m[keep] + (k - 1) * q[keep]) / k).sum()
            rhs = np.r_[rhs, q[keep].sum()]
        regularizer = penalty * np.eye(len(rhs))
        regularizer[0, 0] = 0
        coef = np.linalg.solve(gram + regularizer, rhs)
        if k:
            result[~keep] = (z[~keep] @ coef[:-1])[:, None] + coef[-1] * np.arange(
                k + 1
            ) / k
        else:
            result[~keep, 0] = z[~keep] @ coef
    return np.clip(result, 0, 1)


def calibration(data, outcome, seed):
    training, testing = people(seed)
    responses = observed(outcome)
    p = responses[:, training]
    y = observed(responses[:, testing])
    valid = (np.isfinite(p).sum(axis=1) >= 4) & np.isfinite(y)
    p = p[valid]
    y = y[valid]
    props = data["geometry"][valid]
    edge = data["edges"][valid]
    # One sample per distinct maze. The two repeats stay together.
    rng = np.random.default_rng(seed + 200)
    fold = rng.permutation(len(y)) % 5
    mean, q = pilot_moments(p)
    scores = {}
    for k in (0, 1, 3):
        prob = fit(props, mean, q, fold, k)
        freq = vote_counts(p, k)
        brier = (
            ((prob**2 - 2 * prob * y[:, None] + y[:, None]) * freq).sum(axis=1).mean()
        )
        # Simulate 50 sets of k responses per item to evaluate a practical
        # selection decision. Keep eight images per endpoint side.
        draws = (rng.random((50, len(y), 1)) > freq.cumsum(axis=1)).sum(axis=2)
        estimate = prob[np.arange(len(y)), draws]
        # Break score ties randomly, including those produced by clipping.
        estimate += 1e-12 * rng.random(estimate.shape)
        selected = []
        for side in SIDES:
            idx = np.flatnonzero(edge == side)
            selected.append(y[idx[estimate[:, idx].argsort(axis=1)[:, -8:]]].mean())
        scores[k] = np.array([brier, 100 * np.mean(selected)])
    return scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    with np.load(
        cli.parse_args().directory / "study.npz", allow_pickle=False
    ) as source:
        data = dict(source)
    score_packet(data)
    within = np.where(
        np.isfinite(data["duration"]),
        (data["error"] <= 3) & (data["duration"] <= 3),
        np.nan,
    )
    np.set_printoptions(suppress=True)
    for target, outcome in [
        ("edge", data["accuracy"]),
        ("edge & ≤3s", fast(data)),
        ("within 3 cells & ≤3s", within),
    ]:
        print(target, "Brier / selected rate %, mean of 100 participant partitions")
        results = [calibration(data, outcome, seed) for seed in range(SEED, SEED + 100)]
        for k in (0, 1, 3):
            scores = np.array([r[k] for r in results])
            diff = scores - np.array([r[0] for r in results])
            print(
                k,
                "extra responses per target",
                scores.mean(0),
                "change",
                diff.mean(0),
                "central 90% partition range",
                np.percentile(diff, [5, 95], axis=0),
            )


if __name__ == "__main__":
    main()
