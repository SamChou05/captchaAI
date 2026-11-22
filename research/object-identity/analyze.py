"""Score the recorded MOCHI image judgments against the pinned research data."""

import argparse
import ast
import csv
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).parent
SOURCE = (
    "https://raw.githubusercontent.com/tzler/mochi_code/"
    "96cd1249cee3e910f87a526a82ec7a780e8afeeb/assets/"
)


def source_rows(filename, local):
    if local is None:
        with urlopen(SOURCE + filename, timeout=30) as response:
            text = response.read().decode("utf-8")
    else:
        text = (local / filename).read_text()
    return [r for r in csv.DictReader(io.StringIO(text)) if r["dataset"] == "shapenet"]


def human_data(trials, local):
    raw = source_rows("df_behavior_subjects.csv", local)
    people = sorted({r["subject_id"] for r in raw})
    person_id = {name: n for n, name in enumerate(people)}
    trial_id = {r["trial"]: n for n, r in enumerate(trials)}
    correct = np.full((len(trials), len(people)), np.nan)
    ms = np.full_like(correct, np.nan)
    for r in raw:
        if r["trial"] in trial_id:
            i, j = trial_id[r["trial"]], person_id[r["subject_id"]]
            assert np.isnan(correct[i, j])
            correct[i, j] = float(r["correct"])
            ms[i, j] = float(r["rt"])
    expected = np.array([float(t["human_accuracy"]) for t in trials]) * 2 / 3 + 1 / 3
    assert np.allclose(np.nanmean(correct, axis=1), expected)
    return correct, ms


def select_trials(correct, ms, eligible, rng):
    pilot, validation = np.array_split(rng.permutation(correct.shape[1]), 2)
    enough = np.isfinite(correct[:, pilot]).sum(axis=1) >= 5
    enough &= np.isfinite(correct[:, validation]).sum(axis=1) >= 5
    valid = eligible & enough
    fast = (correct * (ms <= 3000))[valid][:, pilot]
    rank = rng.random(fast.shape)
    rank[np.isnan(fast)] = np.inf
    votes = np.take_along_axis(fast, rank.argsort(axis=1)[:, :5], axis=1)
    selected = np.zeros(len(correct), dtype=bool)
    selected[valid] = votes.sum(axis=1) >= 4
    return selected, validation, valid


def split_sensitivity(correct, ms, eligible, primary, strata):
    """Reuse the designated model read with each of 100 human calibration splits."""
    rng = np.random.default_rng(2026)
    metrics = []
    for _ in range(100):
        selected, holdout, valid = select_trials(correct, ms, eligible, rng)
        human = np.nanmean(correct[selected][:, holdout], axis=1)
        model = primary[selected]
        fast = np.nanmean((correct * (ms <= 3000))[valid][:, holdout], axis=1)
        selected_fast = fast[selected[valid]].mean()
        # Expected speed/accuracy for a random set with the same category,
        # old model difficulty band, and primary model correctness counts.
        _, group = np.unique(strata[valid], return_inverse=True)
        group_fast = np.bincount(group, weights=fast) / np.bincount(group)
        matched_fast = group_fast[group[selected[valid]]].mean()
        metrics.append(
            {
                "items": selected.sum(),
                "heldout_human": human.mean(),
                "model": model.mean(),
                "human_minus_model": (human - model).mean(),
                "primary_misses": int((model == 0).sum()),
                "selected_fast_correct": selected_fast,
                "matched_random_fast_correct": matched_fast,
                "selection_advantage_fast_correct": selected_fast - matched_fast,
            }
        )
    result = {}
    for name in metrics[0]:
        values = [row[name] for row in metrics]
        result[name] = {
            "mean": np.mean(values),
            "central_90pct": np.quantile(values, [0.05, 0.95]).tolist(),
        }
    return result


def read_observers(trials, phase):
    lookup = {t["trial"]: i for i, t in enumerate(trials)}
    votes = np.full((len(trials), 3), np.nan)
    primary = np.full(len(trials), np.nan)
    with (HERE / "responses.csv").open() as f:
        for r in csv.DictReader(f):
            if r["phase"] != phase:
                continue
            i = lookup[r["trial"]]
            order = r["order"]
            observer = int(r["observer"])
            assert sorted(order) == list("012") and r["choice"] in ("1", "2", "3")
            assert 0 <= observer < 3 and np.isnan(votes[i, observer])
            chosen = order[int(r["choice"]) - 1]
            votes[i, observer] = int(chosen == trials[i]["oddity_index"])
            if r["primary"] == "1":
                assert np.isnan(primary[i])
                primary[i] = votes[i, observer]
    return primary, votes


def object_pair(trial):
    names = ast.literal_eval(trial["images"])
    ids = [s.rsplit("_", 1)[0] for s in names]
    assert len(set(ids)) == 2 and ids.count(ids[int(trial["oddity_index"])]) == 1
    return "|".join(sorted(set(ids)))


def gap_interval(pair, gap):
    """Percentile interval for the item-weighted difference, resampling pairs."""
    keys, index = np.unique(pair, return_inverse=True)
    total = np.bincount(index, weights=gap)
    n = np.bincount(index)
    rng = np.random.default_rng(2026)
    draws = rng.integers(len(keys), size=(5000, len(keys)))
    sampled = total[draws].sum(axis=1) / n[draws].sum(axis=1)
    return np.quantile(sampled, [0.025, 0.975]).tolist()


def summarize(local):
    trials = source_rows("benchmark.csv", local)
    old = np.array([float(r["dinov2-giant_svm_avg"]) for r in trials]) * 2 / 3 + 1 / 3
    eligible = old <= 1 / 3 + 1e-10
    correct, ms = human_data(trials, local)
    selected, holdout, _ = select_trials(
        correct, ms, eligible, np.random.default_rng(2026)
    )
    human = np.nanmean(correct[:, holdout], axis=1)
    fast = np.nanmean((correct * (ms <= 3000))[:, holdout], axis=1)
    duration = np.nanmean(ms[:, holdout], axis=1) / 1000
    pair = np.array([object_pair(t) for t in trials])
    primary, votes = read_observers(trials, "sheet")
    control = np.isfinite(primary) & ~eligible
    assert eligible.sum() == 366 and control.sum() == 24 and selected.sum() == 87
    assert np.all(np.isfinite(primary[eligible])) and np.all(old[control] >= 0.9)
    expected = (eligible | control).astype(int) + 2 * selected
    assert np.array_equal(np.isfinite(votes).sum(axis=1), expected)
    groups = {
        "human_selected": selected,
        "other_candidates": eligible & ~selected,
        "all_candidates": eligible,
        "easy_controls": control,
    }
    result = {}
    for key, keep in groups.items():
        gap = human[keep] - primary[keep]
        result[key] = {
            "items": int(keep.sum()),
            "object_pairs": len(set(pair[keep])),
            "old_accuracy": old[keep].mean(),
            "human_accuracy": human[keep].mean(),
            "human_correct_within_3s": fast[keep].mean(),
            "human_mean_seconds": duration[keep].mean(),
            "primary_correct": int(primary[keep].sum()),
            "primary_accuracy": primary[keep].mean(),
            "human_minus_primary": gap.mean(),
            "gap_95pct": gap_interval(pair[keep], gap),
        }
    successes = np.nansum(votes, axis=1).astype(int)
    miss = selected & (primary == 0)
    result["repeated"] = {
        "items_with_0_to_3_correct": np.bincount(
            successes[selected], minlength=4
        ).tolist(),
        "average_accuracy": votes[selected].mean(),
        "accuracy_by_context": votes[selected].mean(axis=0).tolist(),
        "other_reads_correct_after_primary_miss": int(successes[miss].sum()),
        "other_reads_after_primary_miss": int(2 * miss.sum()),
        "all_missed_ids": [
            trials[i]["trial"] for i in np.flatnonzero(selected & (successes == 0))
        ],
    }
    focus, focus_votes = read_observers(trials, "single")
    if np.any(np.isfinite(focus)):
        assert np.array_equal(np.isfinite(focus), selected)
        assert np.array_equal(
            np.isfinite(focus_votes).sum(axis=1), selected.astype(int)
        )
        gap = human[selected] - focus[selected]
        shift = focus[selected] - primary[selected]
        all_missed = selected & (successes == 0) & (focus == 0)
        result["single_triplet"] = {
            "items": int(selected.sum()),
            "correct": int(focus[selected].sum()),
            "accuracy": focus[selected].mean(),
            "human_minus_single": gap.mean(),
            "gap_95pct": gap_interval(pair[selected], gap),
            "single_minus_sheet": shift.mean(),
            "shift_95pct": gap_interval(pair[selected], shift),
            "recovered_after_three_misses": int(
                (selected & (successes == 0) & (focus == 1)).sum()
            ),
            "missed_in_all_four": [
                {
                    "trial": trials[i]["trial"],
                    "category": trials[i]["condition"],
                    "n_human": int(np.isfinite(correct[i, holdout]).sum()),
                    "human_accuracy": human[i],
                    "human_correct_within_3s": fast[i],
                }
                for i in np.flatnonzero(all_missed)
            ],
        }
    strata = np.array(
        [
            f"{t['condition']}:{score > 1 / 6}:{response}"
            for t, score, response in zip(trials, old, primary)
        ]
    )
    result["exploratory_split_sensitivity"] = split_sensitivity(
        correct, ms, eligible, primary, strata
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="local copy of the source CSVs")
    args = parser.parse_args()
    print(json.dumps(summarize(args.source_dir), indent=2, allow_nan=False))
