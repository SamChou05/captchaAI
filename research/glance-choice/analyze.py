"""Estimate the value of brief human recognition tests for choosing an image."""

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from itertools import combinations
from math import comb
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

FOLDER = "reproduce_results_2023"
URL = f"https://objectnet.dev/mvt/data_release/{FOLDER}.zip"
SHA256 = "766dd66bc72a4e9c58975bd2b589994ea3f009e6d871f2daf70f0d3900276696"
SEED = 20261119
BRIEF, TEST, LONG = 50, 100, 10000
PROXIES = (
    "pred_depth_resnet50_torchvision_pretrained",
    "pred_depth_resnet50_clip_linear_classifier",
    "pred_depth_resnet50_clip",
    "pred_depth_resnet50_finetuned",
    "pred_depth_resnet50_linear_classifier",
    "prediction_depths_resnet152",
    "exp_imgs_cscore_learning_speed_proxy",
)


@dataclass
class Data:
    category: np.ndarray
    group: np.ndarray
    features: np.ndarray
    model_accuracy: np.ndarray
    correct: dict[int, np.ndarray]
    lab_rate: np.ndarray


def metadata(path):
    if path is None:
        with urlopen(URL, timeout=60) as response:
            content = response.read()
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Unexpected metadata archive checksum")
    return ZipFile(io.BytesIO(content))


def rows(archive, name):
    with archive.open(f"{FOLDER}/{name}.csv") as source:
        yield from csv.DictReader(io.TextIOWrapper(source, encoding="utf-8"))


def model_features(archive, models, category, objectnet):
    names = [name for name in models[0] if name not in ("", "image", "label")]
    assert len(names) == 58
    answers = np.array([[int(r[n]) for n in names] for r in models])
    correct = answers == category[:, None]
    accuracy = correct.mean(axis=1)
    modal_share = np.array([np.bincount(a).max() for a in answers]) / len(names)
    distinct_share = np.array([len(np.unique(a)) for a in answers]) / len(names)
    measurements = []
    for name in PROXIES:
        values = json.loads(archive.read(f"{FOLDER}/{name}.json"))
        measurements.append([values[r["image"]] for r in models])
    labels = np.eye(50)[category]
    features = np.column_stack(
        [
            labels,
            objectnet,
            labels * objectnet[:, None],
            correct,
            np.array(measurements).T,
            accuracy,
            accuracy**2,
            modal_share,
            distinct_share,
        ]
    )
    return features, accuracy


def read_data(archive):
    labels = json.loads(archive.read(f"{FOLDER}/label_to_idx.json"))
    models = list(rows(archive, "model_predictions_dataframe"))
    index = {r["image"]: i for i, r in enumerate(models)}
    n = len(index)
    assert n == len(models) == 4771
    category = np.array([int(r["label"]) for r in models])
    objectnet = np.array([r["image"].endswith(".png") for r in models])
    features, accuracy = model_features(archive, models, category, objectnet)

    correct = {t: np.zeros(n, dtype=int) for t in (BRIEF, TEST, LONG)}
    counts = {t: np.zeros(n, dtype=int) for t in correct}
    workers = {t: set() for t in correct}
    seen = set()
    latency = []
    for row in rows(archive, "human_responses"):
        time = int(row["image_duration"])
        if time not in correct:
            continue
        i = index[row["image"]]
        worker = row["worker_id"]
        assert labels[row["label"]] == category[i]
        assert (row["objectnet"] == "True") == objectnet[i]
        assert (i, worker) not in seen
        seen.add((i, worker))
        workers[time].add(worker)
        correct[time][i] += row["label"] == row["response"]
        counts[time][i] += 1
        if time == BRIEF:
            latency.append(float(row["response_time"]))
    assert all((c == 7).all() for c in counts.values())
    assert not workers[TEST].intersection(workers[BRIEF] | workers[LONG])
    print(
        f"Online workers at 50 and 100 ms: {len(workers[BRIEF])}, {len(workers[TEST])}"
    )
    print(f"Median response_time at 50 ms: {np.median(latency):.3f} seconds")
    lab_correct = np.zeros(n)
    lab_count = np.zeros(n)
    lab_workers = set()
    for row in rows(archive, "in_person_results"):
        if row["image"] in index and float(row["image_duration"]) == BRIEF / 1000:
            i = index[row["image"]]
            assert labels[row["label"]] == category[i]
            lab_correct[i] += row["label"] == row["response"]
            lab_count[i] += 1
            lab_workers.add(row["worker_id"])
    assert len(lab_workers) == 12 and (lab_count > 0).sum() == 199
    lab_rate = np.divide(
        lab_correct, lab_count, out=np.full(n, np.nan), where=lab_count > 0
    )
    return Data(
        category, 2 * category + objectnet, features, accuracy, correct, lab_rate
    )


def partition(data):
    rng = np.random.default_rng(SEED)
    is_lab = np.isfinite(data.lab_rate)
    train, validation, test = [], [], []
    for group in np.unique(data.group):
        images = rng.permutation(np.flatnonzero((data.group == group) & ~is_lab))
        test.extend(images[:16])
        validation.extend(images[16:24])
        train.extend(images[24:])
    assert (len(train), len(validation), len(test)) == (2172, 800, 1600)
    return np.array(train), np.array(validation), np.array(test), np.flatnonzero(is_lab)


def fit_baseline(data, train, validation, time):
    """Fit on other images. Select and calibrate both variants on 50-ms validation outcomes."""
    x = data.features
    x = (x - x[train].mean(axis=0)) / np.maximum(0.01, x[train].std(axis=0))
    y = data.correct[time][train] / 7
    gram = x[train].T @ x[train]
    target = x[train].T @ (y - y.mean())
    validation_rate = data.correct[BRIEF][validation] / 7
    candidates = []
    for penalty in (1, 10, 100, 1000, 10000):
        weights = np.linalg.solve(gram + penalty * np.eye(len(gram)), target)
        predicted = x @ weights + y.mean()
        columns = np.column_stack([np.ones(len(predicted)), predicted])
        scale = np.linalg.lstsq(columns[validation], validation_rate, rcond=None)[0]
        score = columns @ scale
        error = ((score[validation] - validation_rate) ** 2).mean()
        candidates.append((error, score))
    return min(candidates, key=lambda candidate: candidate[0])[1]


def sample_probabilities(correct, k):
    """P(j correct in k uniformly sampled responses out of seven), by image."""
    by_count = np.array(
        [
            [comb(c, j) * comb(7 - c, k - j) / comb(7, k) for j in range(k + 1)]
            for c in range(8)
        ]
    )
    return by_count[correct]


def reference_rate(data, target, source, k):
    if target == "lab":
        return data.lab_rate[:, None]
    correct = data.correct[target][:, None]
    if target == source:
        # Remove the sampled votes before scoring against the remaining viewers.
        return np.clip((correct - np.arange(k + 1)) / (7 - k), 0, 1)
    return correct / 7


def with_votes(data, baseline, validation, source, k):
    """Fit an update from k votes, weighting each possible count by its probability."""
    probabilities = sample_probabilities(data.correct[source], k)
    reference = reference_rate(data, BRIEF, source, k)
    fractions = np.arange(k + 1) / k
    intercept = np.ones_like(probabilities)
    x = np.stack(np.broadcast_arrays(intercept, baseline[:, None], fractions), axis=-1)
    weight = np.sqrt(probabilities[validation])
    design = (x[validation] * weight[:, :, None]).reshape(-1, 3)
    response = (reference[validation] * weight).ravel()
    return x @ np.linalg.lstsq(design, response, rcond=None)[0]


def selected_accuracy(data, images, target, baseline, long_model, validation):
    """For every pair, average the selected image's success over all possible samples."""
    pairs = []
    for group in np.unique(data.group[images]):
        pairs.extend(combinations(images[data.group[images] == group], 2))
    left, right = np.asarray(pairs).T

    def score(values, source=BRIEF, k=0):
        probability = sample_probabilities(data.correct[source], k)
        y = reference_rate(data, target, source, k)
        delta = values[left, :, None] - values[right, None, :]
        choose_left = (delta > 0) + 0.5 * (delta == 0)
        success = choose_left * y[left, :, None] + (1 - choose_left) * y[right, None, :]
        joint = probability[left, :, None] * probability[right, None, :]
        return (success * joint).sum(axis=(1, 2))

    result = {
        "Random": score(np.zeros_like(baseline[:, None])),
        "Classifier accuracy": score(data.model_accuracy[:, None]),
        "Long-view model": score(long_model[:, None]),
        "Brief-view model": score(baseline[:, None]),
    }
    for k in (1, 3):
        for source in (BRIEF, LONG):
            update = with_votes(data, baseline, validation, source, k)
            result[f"+{k} at {source} ms"] = score(update, source, k)
    return result, left, right


def interval(difference, category):
    # Keep every pair of a given category together, including both sources.
    sums = np.bincount(category, weights=difference, minlength=50)
    counts = np.bincount(category, minlength=50)
    groups = np.random.default_rng(SEED).integers(50, size=(10000, 50))
    samples = sums[groups].sum(axis=1) / counts[groups].sum(axis=1)
    low, high = np.percentile(100 * samples, [2.5, 97.5])
    return f"{100 * difference.mean():+.3f} [{low:+.3f}, {high:+.3f}]"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--archive", type=Path, help="Offline path to reproduce_results_2023.zip"
    )
    with metadata(cli.parse_args().archive) as source:
        data = read_data(source)
    train, validation, test, lab = partition(data)
    baseline = fit_baseline(data, train, validation, BRIEF)
    long_model = fit_baseline(data, train, validation, LONG)
    for title, target, images in [
        ("Separate online viewers, 100 ms", TEST, test),
        ("Other online responses, 50 ms", BRIEF, test),
        ("Lab viewers, 50 ms", "lab", lab),
    ]:
        values, left, right = selected_accuracy(
            data, images, target, baseline, long_model, validation
        )
        category = data.category[left]
        base = values["Brief-view model"]
        print(
            f"\n{title}, {len(base)} pairs. Selected recognition and difference vs brief-view model (pp)"
        )
        for name, value in values.items():
            print(
                f"{name:20} {100 * value.mean():.3f}%  {interval(value - base, category)}"
            )
        brief, long = values["+3 at 50 ms"], values["+3 at 10000 ms"]
        print("Three brief vs three long", interval(brief - long, category))
        if target == TEST:
            gap = np.abs(baseline[left] - baseline[right])
            clear = data.correct[LONG] == 7
            for name, mask in [
                ("gap ≤5 points", gap <= 0.05),
                ("gap >5 points", gap > 0.05),
                ("both 7/7 at 10 s", clear[left] & clear[right]),
            ]:
                print(
                    f"Exploratory {name}, {mask.sum()} pairs, baseline {100 * base[mask].mean():.3f}%"
                )
                for k in (1, 3):
                    gain = values[f"+{k} at 50 ms"] - base
                    print(f"  +{k} at 50 ms", interval(gain[mask], category[mask]))


if __name__ == "__main__":
    main()
