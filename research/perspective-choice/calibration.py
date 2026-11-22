"""Predict later folder pickups from the first conflicting left/right pickup."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = ("layout", "seat", "cue")


def item(row, prefix=""):
    return tuple(row[prefix + k] for k in FIELDS)


def is_conflict(row):
    return row["conflict"] == "1" and row["cue"] in ("left", "right")


def read():
    people = defaultdict(list)
    with gzip.open(ROOT / "trials.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            people[row["file"]].append(row)
    with (ROOT / "forecasts.csv").open() as f:
        obs = {
            (r["arm"], item(r, "prior_"), item(r, "future_")): r
            for r in csv.DictReader(f)
        }
    users, transitions, model = [], [], []
    for uid, rows in enumerate(people.values()):
        rows.sort(key=lambda r: int(r["trial"]))
        first = next(r for r in rows if is_conflict(r))
        users.append((first, rows[0]))
        seen = set()
        for r in rows:
            target = item(r)
            if (
                int(r["trial"]) > int(first["trial"])
                and is_conflict(r)
                and target not in seen
            ):
                fresh = (
                    len(rows) == 41
                    and first["layout"] != r["layout"]
                    and first["seat"] != r["seat"]
                    and all(s[:2] != target[:2] for s in seen)
                )
                transitions.append((uid, r, fresh))
                if fresh:
                    model.append(obs[r["arm"], item(first), target])
            seen.add(target)
    assert len(people) == 188 and len(model) == 336
    assert len({r["pair_id"] for r in model}) == len(obs) == 16
    assert len({(u, item(r)) for u, r, _ in transitions}) == len(transitions)
    return users, transitions, model


def codes(sequence):
    ids = {}
    return np.array([ids.setdefault(x, len(ids)) for x in sequence])


def loss(p, y):
    """Brier score and hit rate for the predicted physical choice."""
    return np.column_stack([(p - y) ** 2, (p >= 0.5) == y])


def as_frame(r):
    return int(r["choice"] == r["speaker"])


def run(reps):
    users, trials, model = read()
    uid = np.array([u for u, _, _ in trials])
    y = np.array([as_frame(r) for _, r, _ in trials])
    cell = codes((r["arm"], item(r)) for _, r, _ in trials)
    ordered = codes((r["arm"], r["schedule"], item(r)) for _, r, _ in trials)
    first = np.array([as_frame(a) for a, _ in users])
    practice = np.array([as_frame(b) for _, b in users])
    block = codes((a["arm"], a["schedule"]) for a, _ in users)
    assert len({(a["arm"], a["schedule"], item(a)) for a, _ in users}) == len(
        np.unique(block)
    )
    valid = np.array([fresh for _, _, fresh in trials])
    ids = uid[valid]
    prior_left = np.array([a["choice"] == "F1" for a, _ in users])[ids]
    left = np.array([r["choice"] == "F1" for _, r, v in trials if v])
    reverse = np.array([users[u][0]["cue"] != r["cue"] for u, r, v in trials if v])
    first_trial = np.array([a["trial"] == "2" for a, _ in users])[ids]
    masks = {
        "all_new_boards": np.ones(len(left), bool),
        "strict": reverse,
        "same_word": ~reverse,
        "strict_first_postpractice": reverse & first_trial,
    }
    assert reverse.sum() == 117 and len(np.unique(ids[reverse])) == 117
    p = {
        k: np.array([float(m[k]) for m in model])
        for k in model[0]
        if k.startswith("p_left")
    }
    assert all(np.all((vals >= 0) & (vals <= 1)) for vals in p.values())
    estimated = loss(
        np.where(prior_left, p["p_left_after_L"], p["p_left_after_R"]), left
    )
    fixed = {
        "observer_original": loss(p["p_left_original"], left),
        "observer_target_only": loss(p["p_left_zero"], left),
        "observer_prior_unknown": loss(p["p_left_unknown"], left),
        "observer_prior_known": estimated,
        "copy_frame": loss(first[ids], y[valid]),
        "copy_side": loss(prior_left.astype(float), left),
    }

    def score(count):
        w = count[uid]

        def others(group, value):
            # A person occurs at most once per item. Remove all bootstrap copies.
            mass = value * w
            return (np.bincount(group, weights=mass)[group] - mass)[valid]

        def fit(group, signal):
            n = others(group, 1)
            hits = others(group, y)
            base = (hits + 0.5) / (n + 1)
            n1 = others(group, signal[uid])
            hits1 = others(group, y * signal[uid])
            p1 = (hits1 + 2 * base) / (n1 + 2)
            p0 = (hits - hits1 + 2 * base) / (n - n1 + 2)
            return base, np.where(signal[ids], p1, p0), p0, p1

        base, own, p0, p1 = fit(cell, first)
        _, neutral, _, _ = fit(cell, practice)
        ordered_base, ordered_own, _, _ = fit(ordered, first)
        donor_n = np.bincount(block, weights=count)[block] - count
        donor_sum = np.bincount(block, weights=count * first)[block] - count * first
        assert np.all(donor_n > 0)
        prob = (donor_sum / donor_n)[ids, None]
        # Probability donor selected screen-left on that same first instruction.
        speaker_left = np.array([a["speaker"] == "F1" for a, _ in users])[ids, None]
        q = np.where(speaker_left, prob, 1 - prob)
        observed = y[valid]
        scores = {
            "population": loss(base, observed),
            "personal": loss(own, observed),
            "matched_other": prob * loss(p1, observed)
            + (1 - prob) * loss(p0, observed),
            "practice": loss(neutral, observed),
            "schedule_population": loss(ordered_base, observed),
            "schedule_personal": loss(ordered_own, observed),
            "observer_matched_other": q * loss(p["p_left_after_L"], left)
            + (1 - q) * loss(p["p_left_after_R"], left),
            **fixed,
        }
        avg = {}
        for name, mask in masks.items():
            weights = count[ids] * mask
            avg[name] = {
                method: (weights @ value) / weights.sum()
                for method, value in scores.items()
            }
        return avg

    estimates = score(np.ones(len(users)))
    samples = np.zeros((reps, len(users)))
    rng = np.random.default_rng(19676)
    for b in np.unique(block):
        cols = np.flatnonzero(block == b)
        samples[:, cols] = rng.multinomial(
            len(cols), np.full(len(cols), 1 / len(cols)), size=reps
        )
    boot = [score(weights) for weights in samples]
    pairs = [
        ("population", "personal"),
        ("matched_other", "personal"),
        ("practice", "personal"),
        ("schedule_population", "schedule_personal"),
        ("observer_target_only", "observer_prior_known"),
        ("observer_prior_unknown", "observer_prior_known"),
        ("observer_matched_other", "observer_prior_known"),
    ]
    print(
        "Median calibration pickup ms", np.median([int(a["rt_ms"]) for a, _ in users])
    )
    for name, values in estimates.items():
        print(f"\n{name} n={masks[name].sum()} people={len(set(ids[masks[name]]))}")
        for method, (brier, acc) in values.items():
            print(f"{method:26s} Brier {brier:.4f}  accuracy {100 * acc:.1f}%")
        for control, updated in pairs:
            diffs = np.array([s[name][control] - s[name][updated] for s in boot])
            lo, hi = np.quantile(diffs * [1, -100], [0.025, 0.975], axis=0)
            print(
                f"{control} to {updated}  95% CI Brier reduction [{lo[0]:.4f},{hi[0]:.4f}]"
                f"  accuracy gain [{lo[1]:.1f},{hi[1]:.1f}] pp"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=3000)
    run(parser.parse_args().reps)
