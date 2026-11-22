"""Score a frozen Codex image choice and two updates using brief human judgments."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze

CHOICES = Path(__file__).with_name("choices.csv")


def load_pairs(archive):
    names = [r["image"] for r in analyze.rows(archive, "model_predictions_dataframe")]
    index = {name: i for i, name in enumerate(names)}
    with CHOICES.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [r["pair_id"] for r in rows] == [f"Q{i:03}" for i in range(1, 81)]
    assert all(r["choice"] in ("L", "R") for r in rows)
    left = np.array([index[r["left_image"]] for r in rows])
    right = np.array([index[r["right_image"]] for r in rows])
    codex = np.array([r["choice"] == "L" for r in rows])
    return left, right, codex


def preference(delta):
    return (delta > 0) + 0.5 * (delta == 0)


def select(data, validation, baseline, left, right, codex):
    probabilities = analyze.sample_probabilities(data.correct[analyze.BRIEF], 3)
    joint = probabilities[left, :, None] * probabilities[right, None, :]
    assert np.allclose(joint.sum(axis=(1, 2)), 1)
    updated = analyze.with_votes(data, baseline, validation, analyze.BRIEF, 3)
    legacy_choice = preference(updated[left, :, None] - updated[right, None, :])

    def average(decision):
        return (joint * decision).sum(axis=(1, 2))

    def override(threshold):
        # The last axes denote the number correct among three 50-ms
        # responses on the left and right, respectively.
        difference = np.arange(4)[:, None] - np.arange(4)[None, :]
        decision = np.where(
            np.abs(difference) >= threshold,
            difference > 0,
            codex[:, None, None],
        )
        return average(decision)

    return {
        "Random": np.full(len(left), 0.5),
        "Legacy": preference(baseline[left] - baseline[right]),
        "Legacy + three": average(legacy_choice),
        "Codex": codex.astype(float),
        "Codex + two-hit margin": override(2),
        "Codex + one-hit margin": override(1),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--archive", type=Path, help="Offline path to reproduce_results_2023.zip"
    )
    with analyze.metadata(cli.parse_args().archive) as archive:
        data = analyze.read_data(archive)
        left, right, codex = load_pairs(archive)
    train, validation, test, _ = analyze.partition(data)
    baseline = analyze.fit_baseline(data, train, validation, analyze.BRIEF)
    both = np.concatenate((left, right))
    assert len(np.unique(both)) == 160 and np.isin(both, test).all()
    assert np.array_equal(data.group[left], data.group[right])
    assert (
        len(np.unique(data.category[left])) == 50
        and len(np.unique(data.group[left])) == 80
    )
    near = np.abs(baseline[left] - baseline[right]) <= 0.05
    for source in (0, 1):
        included = data.group[left] % 2 == source
        assert included.sum() == 40 and (included & near).sum() == 30

    choices = select(data, validation, baseline, left, right, codex)
    reference = data.correct[analyze.TEST] / 7
    recognition = {}
    for name, prob_left in choices.items():
        recognition[name] = (
            prob_left * reference[left] + (1 - prob_left) * reference[right]
        )
    groups = [
        ("Near ties (primary)", near),
        ("Wider gaps (secondary)", ~near),
        ("All pairs (secondary)", np.ones(len(near), dtype=bool)),
    ]
    comparisons = [
        ("Codex + two-hit margin", "Codex"),
        ("Codex + one-hit margin", "Codex"),
        ("Legacy + three", "Legacy"),
        ("Codex", "Legacy"),
        ("Codex", "Legacy + three"),
    ]
    for tag, group in groups:
        category = data.category[left][group]
        print(f"\n{tag}, {group.sum()} pairs, {len(np.unique(category))} categories")
        for name, values in recognition.items():
            print(f"{name:24} {100 * values[group].mean():.3f}% recognition")
        for a, b in comparisons:
            difference = (recognition[a] - recognition[b])[group]
            print(f"{a} vs {b}: {analyze.interval(difference, category)} pp")
        for name in ("Codex + two-hit margin", "Codex + one-hit margin"):
            changed = np.abs(choices[name] - codex)
            print(f"{name}: overrides {100 * changed[group].mean():.2f}% of choices")


if __name__ == "__main__":
    main()
