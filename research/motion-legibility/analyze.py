"""Can a few human taps teach a predictor which moving shapes people can see?"""

import argparse
import csv
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).parent
URL = (
    "https://huggingface.co/datasets/bethgelab/motion_energy_segmentation_datasets/"
    "resolve/146d8fcc9f2a2785d071e5fd4038448e66c02727/human_subject_study_responses.csv"
)


def load(source):
    if source is None:
        with urlopen(URL, timeout=60) as f:
            text = f.read().decode()
    else:
        text = source.read_text()
    correct = np.full((500, 14), np.nan)
    rt = np.full_like(correct, np.nan)
    margins = np.full((500, 42), np.nan)
    specialist = np.full(500, np.nan)
    for r in csv.DictReader(io.StringIO(text)):
        if r["subset"] != "test":
            continue
        i = int(r["sample_index"])
        if r["type"] == "human":
            j = int(float(r["human_index"]))
            assert np.isnan(correct[i, j])
            correct[i, j] = r["correct"] == "True"
            rt[i, j] = float(r["response_time"]) if r["response_time"] else np.inf
        else:
            j = int(float(r["model_index"]))
            assert np.isnan(margins[i, j])
            margins[i, j] = float(r["target_iou"]) - float(r["distractor_iou"])
            if r["model"] == "Motion Energy":
                assert j == 19
                specialist[i] = r["correct"] == "True"
    assert np.isfinite(correct).all() and np.isfinite(margins).all()
    assert np.array_equal(specialist, margins[:, 19] > 0)
    with (HERE / "generator_features.csv").open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["sample_index"]))
    assert [int(r["sample_index"]) for r in rows] == list(range(500))

    def column(name):
        return np.array([float(r[name]) for r in rows])

    dots = column("number_of_informative_dots")
    separation = 1 - column("candidate_iou")
    physics = np.column_stack(
        (
            np.log1p(dots),
            column("random_dot_density"),
            column("dot_lifetime_frames"),
            column("relative_speed_px_per_frame"),
            column("foreground_speed_px_per_frame"),
            column("background_speed_px_per_frame"),
            column("target_area_fraction"),
            column("distractor_area_fraction"),
            separation,
            column("target_compactness"),
            column("distractor_compactness"),
            np.log1p(column("distinct_informative_tracks")),
        )
    )
    x = np.column_stack((physics, margins[:, 19], margins.mean(axis=1)))
    automatic = {
        "informative dots": dots,
        "informative foreground": column("foreground_informative_dot_frames"),
        "distinct tracks": column("distinct_informative_tracks"),
        "shape separation": separation,
        "specialist margin": margins[:, 19],
        "42 model mean margin": margins.mean(axis=1),
    }
    groups = column("shape_and_path_group_98")
    return correct, rt, x, specialist, automatic, groups


def fit(x, training, target, test):
    mean = x[training].mean(axis=0)
    sd = x[training].std(axis=0)
    sd[sd < 1e-10] = 1
    standardized = (x - mean) / sd
    a = standardized[training]
    w = np.linalg.solve(
        a.T @ a + 10 * np.eye(a.shape[1]), a.T @ (target - target.mean())
    )
    return standardized[test] @ w + target.mean()


def choose(score, outcome):
    """Average human outcome of the higher-scoring clip over every unordered pair."""
    # Rank minus one is the number of partners this item beats, including half credit for ties.
    return np.average(outcome, weights=rankdata(score) - 1)


def close_comparison(preds, outcome):
    """Compare clips where the human-trained automatic forecast is nearly tied."""
    i, j = np.triu_indices(len(outcome), 1)
    base = preds["four x 300"]
    augmented = preds["four x 300 plus 3 on each"]
    keep = np.abs(base[i] - base[j]) <= 0.05
    i, j = i[keep], j[keep]
    gain = (np.sign(augmented[i] - augmented[j]) - np.sign(base[i] - base[j])) / 2
    return {
        "fraction close": keep.mean(),
        "same-item gain close pairs": 100 * np.mean(gain * (outcome[i] - outcome[j])),
    }


def policies(y, x, auto, train, test, acquire, evaluation, rng):
    one = y[train, rng.choice(acquire, len(train))]
    subset = train[:60]
    five = np.mean(y[subset][:, acquire[:5]], axis=1)
    known = np.mean(y[train][:, acquire[3:]], axis=1)
    extra = y[:, acquire[:3]].mean(axis=1)
    preds = {name: score[test] for name, score in auto.items()}
    preds.update(
        {
            "one x 300": fit(x, train, one, test),
            "five x 60": fit(x, subset, five, test),
            "four x 300": fit(x, train, known, test),
            "four x 300 plus 3 on each": fit(
                np.column_stack((x, extra)), train, known, test
            ),
        }
    )
    outcome = y[test][:, evaluation].mean(axis=1)
    values = {k: 100 * choose(s, outcome) for k, s in preds.items()}
    values.update(close_comparison(preds, outcome))
    values["random"] = 100 * outcome.mean()
    for label in auto:
        values["one x 300 minus " + label] = values["one x 300"] - values[label]
    values["same-item gain"] = (
        values["four x 300 plus 3 on each"] - values["four x 300"]
    )
    return values


def timing_among_passes(x, y, rt, correct, train, test, acquire, evaluation):
    """Keep only scenes where all three pilot choices passed, then test their timing."""
    passed = correct[:, acquire[:3]].all(axis=1)
    train, test = train[passed[train]], test[passed[test]]
    duration = np.zeros(len(x))
    duration[passed] = np.log(rt[passed][:, acquire[:3]]).mean(axis=1)
    target = y[train][:, acquire[3:]].mean(axis=1)
    base = fit(x, train, target, test)
    extra = fit(np.column_stack((x, duration)), train, target, test)
    outcome = y[test][:, evaluation].mean(axis=1)
    return {
        "all three passed fraction": passed.mean(),
        "baseline given three passes": 100 * choose(base, outcome),
        "gain adding timing of passes": 100
        * (choose(extra, outcome) - choose(base, outcome)),
    }


def partition(groups, rng):
    """Keep near-duplicate shapes and paths in the same partition."""
    train = []
    for g in rng.permutation(np.unique(groups)):
        members = np.flatnonzero(groups == g)
        if len(train) + len(members) <= 300:
            train.extend(members)
        if len(train) == 300:
            break
    assert len(train) == 300
    test = np.setdiff1d(np.arange(len(groups)), train)
    assert set(groups[train]).isdisjoint(groups[test])
    return rng.permutation(train), test


def splits(correct, rt, x, specialist, auto, groups):
    rng = np.random.default_rng(7832)
    out = []
    fast = correct * (rt <= 1500)
    for _ in range(100):
        train, test = partition(groups, rng)
        acquire, evaluation = np.split(rng.permutation(correct.shape[1]), [7])
        row = {}
        for name, y in [("accuracy", correct), ("fast", fast)]:
            values = policies(y, x, auto, train, test, acquire, evaluation, rng)
            values.update(
                timing_among_passes(x, y, rt, correct, train, test, acquire, evaluation)
            )
            row.update({name + " | " + k: v for k, v in values.items()})
        chosen = fast[:, acquire[:5]].sum(axis=1) >= 4
        row["pilot | n"] = int(chosen.sum())
        row["pilot | human"] = correct[chosen][:, evaluation].mean()
        row["pilot | specialist"] = specialist[chosen].mean()
        missed = chosen & (specialist == 0)
        row["pilot & specialist miss | n"] = int(missed.sum())
        row["pilot & specialist miss | human"] = (
            correct[missed][:, evaluation].mean() if missed.any() else np.nan
        )
        out.append(row)
    summary = {}
    for key in out[0]:
        a = np.array([r[key] for r in out])
        summary[key] = [float(np.nanmean(a)), *np.nanquantile(a, [0.05, 0.95]).tolist()]
    return summary


def summarize(source, omit9):
    correct, rt, x, specialist, auto, groups = load(source)
    if omit9:
        correct = np.delete(correct, 9, axis=1)
        rt = np.delete(rt, 9, axis=1)
    with (HERE / "observations.csv").open() as f:
        packet = list(csv.DictReader(f))
    indices = [int(r["source_index"]) for r in packet]
    assert len(indices) == len(set(indices)) == 24
    return {
        "all_human": correct.mean(),
        "median_rt_ms_answered": np.median(rt[np.isfinite(rt)]),
        "specialist": specialist.mean(),
        "human_on_specialist_misses": correct[specialist == 0].mean(),
        "packet_human": correct[indices].mean(),
        "packet_specialist_count": int(specialist[indices].sum()),
        "packet_sheet_count": sum(r["key"] == r["response"] for r in packet),
        "mean_and_central_90pct_across_splits": splits(
            correct, rt, x, specialist, auto, groups
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="local human_subject_study_responses.csv"
    )
    parser.add_argument(
        "--omit9", action="store_true", help="sensitivity to participant selection"
    )
    args = parser.parse_args()
    print(json.dumps(summarize(args.source, args.omit9), indent=2, allow_nan=False))
