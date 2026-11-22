"""Score the recorded physics judgments and estimate how much five taps add."""

import csv
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).parent
URL = (
    "https://raw.githubusercontent.com/flxsosa/physics_abstraction/"
    "21152f20d746ad2157cd25d414d65aa93db83c14/data/empirical/"
    "raw_anonymized_data_exp1.csv"
)


def load_humans(scenes):
    with urlopen(URL, timeout=30) as response:
        source = csv.DictReader(io.StringIO(response.read().decode()))
    rows = [r for r in source if r["task"] == "response"]
    people = sorted({r["subject_id"] for r in rows})
    assert len(rows) == 2256 and len(scenes) == 48 and len(people) == 47
    correct = np.full((48, 47), np.nan)
    seconds = np.full_like(correct, np.nan)
    for row in rows:
        i, j = scenes.index(row["scene"]), people.index(row["subject_id"])
        assert np.isnan(correct[i, j])
        hit = row["scene_col"] == "yes"
        assert hit == ("_yescol_" in scenes[i])
        match = row["response"] == row["correct_response"]
        assert match == (row["correct"] == "True")
        correct[i, j] = match
        seconds[i, j] = float(row["rt"]) / 1000
    assert np.isfinite(correct).all() and np.isfinite(seconds).all()
    return correct, seconds


def forecast(features, outcome, folds):
    """Fit on three quarters of the scenes, predict the remaining quarter."""
    predictions = np.empty_like(outcome)
    for fold in np.unique(folds):
        test = folds == fold
        assert test.sum() == 12
        mu = features[~test].mean(axis=0)
        sd = features[~test].std(axis=0)
        sd[sd < 1e-10] = 1
        x = (features - mu) / sd
        train = x[~test]
        y = outcome[~test]
        w = np.linalg.solve(
            train.T @ train + np.eye(train.shape[1]), train.T @ (y - y.mean())
        )
        predictions[test] = np.clip(y.mean() + x[test] @ w, 0, 1)
    return predictions


def spread(values):
    values = np.array(values)
    return {
        "mean": float(values.mean()),
        "central_90pct": np.quantile(values, [0.05, 0.95]).tolist(),
    }


def split_estimates(features, correct, fast, model, folds):
    rng = np.random.default_rng(2026)
    out = []
    for _ in range(100):
        pilot, fitting, testing = np.split(rng.permutation(47), [5, 26])
        keep = fast[:, pilot].sum(axis=1) >= 4
        other = np.r_[fitting, testing]
        result = {
            "selected_count": keep.sum(),
            "selected_human_accuracy": correct[keep][:, other].mean(),
            "selected_human_fast_correct": fast[keep][:, other].mean(),
            "selected_model_accuracy": model[keep].mean(),
        }
        for name, target in [("accuracy", correct), ("fast_correct", fast)]:
            y = target[:, fitting].mean(axis=1)
            actual = target[:, testing].mean(axis=1)
            votes = target[:, pilot].mean(axis=1)
            for label, x in features.items():
                without = forecast(x, y, folds)
                augmented = forecast(np.column_stack((x, votes)), y, folds)
                errors = [
                    100 * np.sqrt(np.mean((values - actual) ** 2))
                    for values in [without, augmented]
                ]
                prefix = f"{name}.{label}"
                result[prefix + ".rmse_pp"] = errors[0]
                result[prefix + ".with_votes_pp"] = errors[1]
                result[prefix + ".reduction_pp"] = errors[0] - errors[1]
        out.append(result)
    return {key: spread([r[key] for r in out]) for key in out[0]}


def summary():
    with (HERE / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    scenes = [r["source_file"] for r in rows]
    assert len(set(scenes)) == 48
    correct, seconds = load_humans(scenes)
    fast = correct * (seconds <= 2)
    truth = np.array(["_yescol_" in s for s in scenes])
    direct = np.array(["_yessp_" in s for s in scenes])
    horizon = np.array([s.split("_")[0] for s in scenes])
    fold = np.array([int(Path(s).stem[-1]) for s in scenes])
    votes = np.array([[r["choice_" + k] for k in "abc"] for r in rows])
    assert set(votes.ravel()) <= {"YES", "NO"}
    right = (votes == "YES") == truth[:, None]
    belief = np.array([[int(r["pct_yes_" + k]) / 100 for k in "abc"] for r in rows])
    assert (belief >= 0).all() and (belief <= 1).all()
    belief = np.where(truth[:, None], belief, 1 - belief)
    # Blend observer contexts to obtain a stronger baseline for predicting people.
    x = np.column_stack(
        (
            truth,
            direct,
            horizon == "med",
            horizon == "high",
            right.mean(axis=1),
            belief.mean(axis=1),
        )
    )
    noisy_hit = np.array(
        [[float(r["p_hit_original_2pct"]), float(r["p_hit_sigma12"])] for r in rows]
    )
    physics = np.column_stack(
        (
            np.where(truth[:, None], noisy_hit, 1 - noisy_hit),
            [int(r["ticks_exact"]) for r in rows],
            [int(r["ramp_contact"]) for r in rows],
        )
    )
    features = {
        "conditions_only": x[:, :4],
        "codex": x,
        "codex_and_physics": np.column_stack((x, physics)),
    }
    groups = {"all": np.ones(len(scenes), dtype=bool)}
    for name, cond in [("direct", direct), ("indirect", ~direct)]:
        groups[name] = cond
        for length in ("low", "med", "high"):
            groups[name + "." + length] = cond & (horizon == length)
    groups["43_standard_length_clips"] = np.array(
        [int(r["frames"]) == 65 for r in rows]
    )
    stats = {}
    for name, keep in groups.items():
        stats[name] = {
            "scenes": int(keep.sum()),
            "human_accuracy": correct[keep].mean(),
            "human_correct_within_2s": fast[keep].mean(),
            "median_human_seconds": np.median(seconds[keep]),
            "n_correct_by_context": right[keep].sum(axis=0).tolist(),
            "correct_by_majority": int((right[keep].sum(axis=1) >= 2).sum()),
        }
    stats["missed_by_all"] = [
        {
            "trial": rows[i]["trial"],
            "source": scenes[i],
            "human_correct": int(correct[i].sum()),
            "human_fast_correct": int(fast[i].sum()),
        }
        for i in np.flatnonzero(right.sum(axis=1) == 0)
    ]
    stats["splits"] = split_estimates(features, correct, fast, right[:, 2], fold)
    return stats


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, allow_nan=False))
