"""How much can one timed press tell us about expected speech completion?"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).parent
STORAGE = "https://files.osf.io/v1/resources/89tdz/providers/osfstorage/"
RESPONSES = STORAGE + "6310c8eb6ff5ae039e153512/?zip="
RESPONSE_DIGEST = "50a29d00cf91fb4b2d63cd287f96d9284fab9d1ace66f150756eb88ebedab390"


def fetch(url):
    with urlopen(url, timeout=180) as f:
        return f.read()


def read_sources(archive):
    """Recover each first button press with its matching question and listener."""
    with (HERE / "features.csv").open() as f:
        items = list(csv.DictReader(f))
    keys = [r["stimulus"] for r in items]
    assert all(
        a.endswith("C") and a[:-1] + "U" == b
        for a, b in zip(keys[::2], keys[1::2], strict=True)
    )
    lookup = {k: n for n, k in enumerate(keys)}
    offset = np.full((len(items), 113), np.nan)
    sequence = np.full((113, 77), -1)
    arm = []
    ids = []
    source = archive if archive else io.BytesIO(fetch(RESPONSES))
    digest = hashlib.sha256()
    with zipfile.ZipFile(source) as z:
        # Only the 113 retained files, excluding the 'discarded' directory.
        files = sorted(n for n in z.namelist() if "/" not in n and n.endswith(".csv"))
        assert len(files) == 113
        for person, file in enumerate(files):
            raw = z.read(file)
            digest.update(raw)
            rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            # At the break, PsychoPy logs one press on the preceding row.
            # As in the source analysis, align each non-empty column by order.
            trials = [r for r in rows if r["secondaudio"]]
            presses = [float(r["key_resp_2.rt"]) for r in rows if r["key_resp_2.rt"]]
            assert len(trials) == len(presses) == 79
            ids.append(trials[0]["id"])
            arm.append(trials[0]["counterbalancing"])
            seen = []
            for r, press in zip(trials, presses, strict=True):
                q = Path(r["firstaudio"]).stem
                assert Path(r["secondaudio"]).stem == q[:-1] + "A"
                if q in lookup:
                    index = lookup[q]
                    seen.append(index)
                    offset[index, person] = press - float(
                        items[index]["answer_duration"]
                    )
            assert len(seen) == len(set(seen)) == 77
            sequence[person] = seen
    assert digest.hexdigest() == RESPONSE_DIGEST
    assert len(set(ids)) == 113 and np.isfinite(offset).sum() == 8701
    return items, offset, sequence, np.array(arm), ids


def predict(features, outcome, folds):
    estimates = np.empty(len(outcome))
    for held in folds:
        train = np.ones(len(outcome), dtype=bool)
        train[held] = False
        scale = features[train].std(axis=0)
        scale[scale < 1e-6] = 1
        x = (features - features[train].mean(axis=0)) / scale
        a = x[train]
        mean = outcome[train].mean()
        w = np.linalg.solve(
            a.T @ a + 10 * np.eye(a.shape[1]), a.T @ (outcome[train] - mean)
        )
        estimates[held] = np.clip(mean + x[held] @ w, 0, 1)
    return estimates


def delta(y):
    """Constraining minus unconstraining context for the same answer audio."""
    return y[::2] - y[1::2]


def distribution(rows):
    result = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        result[key] = [np.mean(vals), *np.quantile(vals, [0.05, 0.95])]
    return result


def contrast(labels, groups):
    """Resample people within each presentation list and resample answer pairs."""
    rng = np.random.default_rng(784)
    y = np.nanmean(labels, axis=1)
    effects = []
    for _ in range(2000):
        ids = np.concatenate([rng.choice(g, len(g)) for g in groups])
        diff = delta(np.nanmean(labels[:, ids], axis=1))
        effects.append(rng.choice(diff, len(diff)).mean())
    scores = []
    for _ in range(100):
        halves = [np.array_split(rng.permutation(g), 2) for g in groups]
        a, b = [
            np.nanmean(labels[:, np.concatenate(part)], axis=1) for part in zip(*halves)
        ]
        scores.append(
            {
                "item_correlation": np.corrcoef(a, b)[0, 1],
                "paired_shift_correlation": np.corrcoef(delta(a), delta(b))[0, 1],
                "same_sign_half_ties": (
                    (1 + np.sign(delta(a)) * np.sign(delta(b))) / 2
                ).mean(),
            }
        )
    return {
        "constraining": y[::2].mean(),
        "unconstraining": y[1::2].mean(),
        "mean_shift": delta(y).mean(),
        "mean_absolute_shift": np.abs(delta(y)).mean(),
        "two_way_bootstrap_95pct": np.quantile(effects, [0.025, 0.975]).tolist(),
        "split_half": distribution(scores),
    }


def rmse(y, p):
    return 100 * np.sqrt(np.mean((p - y) ** 2))


def clip_estimates(items, offset, early, groups):
    columns = [k for k in items[0] if k not in ("stimulus", "decoded_answer_duration")]
    x = np.array([[float(r[key]) for key in columns] for r in items])
    assert np.isfinite(x).all() and columns[5] == "question_words"
    rng = np.random.default_rng(1841)
    pairs = np.arange(len(items)).reshape(-1, 2)
    rows = []
    for _ in range(100):
        # The same person keeps the same role for every trial.
        panels = [np.split(rng.permutation(g), [5, 30]) for g in groups]
        fit = np.concatenate([p[1] for p in panels])
        test = np.concatenate([p[2] for p in panels])
        train_rate = np.nanmean(early[:, fit], axis=1)
        test_rate = np.nanmean(early[:, test], axis=1)
        folds = [
            pairs[f].ravel() for f in np.array_split(rng.permutation(len(pairs)), 5)
        ]
        inputs = {
            "duration_and_text_lengths": x[:, :6],
            "with_pauses": x[:, :10],
            "specialists": x,
        }
        for n in (1, 3, 5):
            people = np.concatenate([p[0][:n] for p in panels])
            fraction = np.nanmean(early[:, people], axis=1)
            speed = np.nanmean(np.clip(offset[:, people], -1, 1), axis=1)
            inputs[f"plus{n}"] = np.column_stack((x, fraction))
            inputs[f"timed{n}"] = np.column_stack((x, fraction, speed))
        result = {}
        for name, features in inputs.items():
            pred = predict(features, train_rate, folds)
            result[name] = rmse(test_rate, pred)
            # Pick the context more likely to elicit a premature press for error review.
            select = 0.5 + 0.5 * np.sign(delta(pred))
            result[name + "_riskier_context"] = (
                100 * (test_rate[1::2] + select * delta(test_rate)).mean()
            )
        for name in ("plus1", "plus3", "timed1", "timed3"):
            result[name + "_rmse_improvement"] = result["specialists"] - result[name]
            result[name + "_context_improvement"] = (
                result[name + "_riskier_context"]
                - result["specialists_riskier_context"]
            )
        rows.append(result)
    return distribution(rows)


def individual_tendencies(offset, sequence, arm, ids, motor_file):
    """Predict a new participant's later presses using their earliest observed presses."""
    raw = (
        motor_file.read_bytes()
        if motor_file
        else fetch("https://osf.io/download/xavbn/")
    )
    assert (
        hashlib.sha256(raw).hexdigest()
        == "bd4ee565bfa7dade38b4f2b25ec0f5a015197dd3656458ecc41332410b954100"
    )
    motor = {
        r["id"]: r["gng_GoCorrRT"] for r in csv.DictReader(io.StringIO(raw.decode()))
    }
    rt = np.array([float(motor[person]) for person in ids])
    x = np.column_stack((arm == "A", rt))
    t = offset[sequence, np.arange(len(ids))[:, None]]
    assert np.isfinite(t).all()
    keep = (t < -1).mean(axis=1) < 0.1
    return {
        "all": forecast_people(x, t),
        "fewer_extreme_presses": forecast_people(x[keep], t[keep]),
    }


def forecast_people(x, t):
    y = (t[:, 5:] < -0.2).mean(axis=1)
    rng = np.random.default_rng(881)
    errors = []
    for _ in range(100):
        folds = np.array_split(rng.permutation(len(y)), 5)
        scores = {"list_and_motor": rmse(y, predict(x, y, folds))}
        for k in (1, 3, 5):
            beginning = t[:, :k]
            features = np.column_stack(
                (
                    x,
                    (beginning < -0.2).mean(axis=1),
                    np.clip(beginning, -1, 1).mean(axis=1),
                )
            )
            score = rmse(y, predict(features, y, folds))
            scores[f"plus{k}"] = score
            scores[f"improvement{k}"] = scores["list_and_motor"] - score
        errors.append(scores)
    return {"n": len(y), "split_stats": distribution(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, help="local OSF data folder ZIP")
    parser.add_argument("--motor", type=Path, help="local OSF all_processed_data.csv")
    args = parser.parse_args()
    items, offset, sequence, arm, ids = read_sources(args.responses)
    groups = [np.flatnonzero(arm == a) for a in dict.fromkeys(arm)]
    early = np.where(np.isfinite(offset), offset < -0.2, np.nan)
    duration = np.array(
        [float(r["question_duration"]) + float(r["answer_duration"]) for r in items]
    )
    full_audio = np.array(
        [
            float(r["question_duration"]) + float(r["decoded_answer_duration"])
            for r in items
        ]
    )
    result = {
        "clips": len(items),
        "participants": len(arm),
        "presses": int(np.isfinite(offset).sum()),
        "median_audio_seconds": np.median(full_audio),
        "median_question_duration_plus_press_seconds": np.nanmedian(
            offset + duration[:, None]
        ),
        "median_press_offset_seconds": np.nanmedian(offset),
        "early_rate": contrast(early, groups),
        "offset_clipped_at_1s": contrast(np.clip(offset, -1, 1), groups),
        "forecast_split_mean_and_central_90pct": clip_estimates(
            items, offset, early, groups
        ),
        "personal_early_propensity": individual_tendencies(
            offset, sequence, arm, ids, args.motor
        ),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
