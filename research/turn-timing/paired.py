"""Evaluate what two linked presses per listener teach about a fresh listener."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import fetch, read_sources

WARNKE = "https://files.osf.io/v1/resources/9fvtc/providers/osfstorage/636d3b5064d67e0811a07b33"
DIGEST = "f06139b41486b408ebdf7e93caa7dd4be5954e77d1da5e7441a34feaff4fb3fa"


def episodes(archive):
    items, offsets, sequence, arm, _ = read_sources(archive)
    columns = [
        "answer_duration",
        "question_duration",
        "constrained",
        "smart_both_minus200",
        "livekit_minus1",
    ]
    content = np.array([[float(r[k]) for k in columns] for r in items])
    first, second = sequence[:, :2].T
    assert len(first) == 113 and np.all(first // 2 != second // 2)
    people = np.arange(len(first))
    t = offsets[first, people]
    later = offsets[second, people]
    assert np.isfinite(t).all() and np.isfinite(later).all()
    # Frame the task as predicting offsets from actual endpoints in an offline simulator.
    x = np.column_stack((arm == arm[0], content[first], content[second]))
    y = np.column_stack((np.clip(later, -1, 1), later < -0.2))
    signals = np.array(
        [
            float(r["decoded_answer_duration"]) + float(r["question_duration"])
            for r in items
        ]
    )
    seconds = signals[first] + signals[second]
    return x, y, t, sequence[:, :2] // 2, arm, seconds


def fit(train, y, test):
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-6] = 1
    a = (train - mean) / scale
    b = (test - mean) / scale
    center = y.mean(axis=0)
    weights = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ (y - center))
    return np.clip(b @ weights + center, [-1, 0], [1, 1])


def predictions(x, y, t, families, arms):
    rng = np.random.default_rng(127)
    estimates = {
        k: np.empty_like(y)
        for k in [
            "population_mean",
            "population_median",
            "offset_only",
            "acoustic",
            "linked",
            "shuffled_links",
            "copy_first",
        ]
    }
    z = np.clip(t, -1, 1)
    for i in range(len(x)):
        use = ~np.isin(families, families[i]).any(axis=1)
        assert not use[i] and use.sum() > 0
        history = z[use].copy()
        target = np.r_[x[i], z[i]]
        estimates["population_mean"][i] = y[use].mean(axis=0)
        estimates["population_median"][i] = np.median(y[use, 0]), y[use, 1].mean()
        estimates["offset_only"][i] = fit(z[use, None], y[use], np.array([z[i]]))
        estimates["acoustic"][i] = fit(x[use], y[use], x[i])
        estimates["linked"][i] = fit(np.column_stack((x[use], history)), y[use], target)
        estimates["copy_first"][i] = z[i], z[i] < -0.2
        fake = []
        groups = [arms[use] == k for k in np.unique(arms)]
        for _ in range(50):
            for group in groups:
                history[group] = rng.permutation(history[group])
            fake.append(fit(np.column_stack((x[use], history)), y[use], target))
        estimates["shuffled_links"][i] = np.mean(fake, axis=0)
    return estimates


def scores(ys, predictions, use):
    scores = {"n": int(use.sum())}
    errors = {}
    for name, pred in predictions.items():
        offset, early = (ys[use] - pred[use]).T
        errors[name] = 1000 * np.abs(offset)
        scores[name] = {
            "mae_ms": errors[name].mean(),
            "rmse_ms": 1000 * np.sqrt(np.mean(offset**2)),
            "brier_early": np.mean(early**2),
        }
    draw = np.random.default_rng(771).integers(use.sum(), size=(10000, use.sum()))
    for baseline, intervention in [
        ("population_mean", "linked"),
        ("acoustic", "linked"),
        ("shuffled_links", "linked"),
        ("population_mean", "offset_only"),
        ("population_median", "offset_only"),
    ]:
        gain = errors[baseline] - errors[intervention]
        scores[intervention + "_mae_gain_over_" + baseline] = {
            "ms": gain.mean(),
            "paired_95pct": np.quantile(
                gain[draw].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    return scores


def second_study(source):
    raw = source.read_bytes() if source else fetch(WARNKE)
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    by_person = defaultdict(list)
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        bias = float(row["bias"])
        if not np.isfinite(bias):
            continue
        assert abs(float(row["RT"]) - float(row["length"]) - bias) < 0.0001
        if float(row["length"]) <= 5:
            by_person[row["participant"]].append((int(row["order"]), bias))
    assert len(by_person) == 120
    pairs = np.array([[t for _, t in sorted(rows)[:2]] for rows in by_person.values()])
    return np.clip(pairs, -1, 1)


def cross_errors(train, test):
    """Fit one slope from linked presses and compare with predictions ignoring the link."""
    first, second = train.T
    spread = np.std(first)
    z = (first - first.mean()) / spread
    slope = z @ (second - second.mean()) / (len(train) + 10)
    estimate = second.mean() + slope * (test[:, 0] - first.mean()) / spread
    # The studies have different offsets. Center using other target listeners'
    # first presses only, without looking at any second press in the target study.
    initial = test[:, 0]
    center = (initial.sum() - initial) / (len(initial) - 1)
    calibrated = center + slope * (initial - center) / spread
    values = [
        np.median(second),
        np.mean(second),
        test[:, 0],
        np.clip(estimate, -1, 1),
        center,
        (initial + center) / 2,
        np.clip(calibrated, -1, 1),
    ]
    return np.array([1000 * np.mean(np.abs(p - test[:, 1])) for p in values])


def transfer(train, test):
    point = cross_errors(train, test)
    rng = np.random.default_rng(917)
    boot = []
    for _ in range(2000):
        a = train[rng.integers(len(train), size=len(train))]
        b = test[rng.integers(len(test), size=len(test))]
        boot.append(cross_errors(a, b))
    arr = np.array(boot)
    return {
        "n_train": len(train),
        "n_test": len(test),
        "source_median_mae_ms": point[0],
        "source_mean_mae_ms": point[1],
        "copy_first_mae_ms": point[2],
        "learned_mae_ms": point[3],
        "other_firsts_in_target_mae_ms": point[4],
        "halfway_mae_ms": point[5],
        "recentered_mae_ms": point[6],
        "gain_vs_median_95pct_ms": np.quantile(
            arr[:, 0] - arr[:, 3], [0.025, 0.975]
        ).tolist(),
        "gain_vs_copy_95pct_ms": np.quantile(
            arr[:, 2] - arr[:, 3], [0.025, 0.975]
        ).tolist(),
        "recentered_gain_vs_other_firsts_95pct_ms": np.quantile(
            arr[:, 4] - arr[:, 6], [0.025, 0.975]
        ).tolist(),
        "recentered_gain_vs_halfway_95pct_ms": np.quantile(
            arr[:, 5] - arr[:, 6], [0.025, 0.975]
        ).tolist(),
    }


def summarize(archive, warnke):
    x, y, prior, families, arm, seconds = episodes(archive)
    outputs = predictions(x, y, prior, families, arm)
    first = np.column_stack((np.clip(prior, -1, 1), y[:, 0]))
    second = second_study(warnke)
    return {
        "median_total_audio_seconds": np.median(seconds),
        "symmetric_95pct_first_offset_window_seconds": np.quantile(
            np.abs(prior), 0.95, method="higher"
        ),
        "all": scores(y, outputs, np.ones(len(prior), dtype=bool)),
        "first_within_500ms": scores(y, outputs, np.abs(prior) <= 0.5),
        "gambi_to_warnke": transfer(first, second),
        "warnke_to_gambi": transfer(second, first),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="zipped response metadata")
    parser.add_argument(
        "--warnke", type=Path, help="EOT_all_data_no_fillers.csv from the second study"
    )
    args = parser.parse_args()
    print(json.dumps(summarize(args.archive, args.warnke), indent=2))
