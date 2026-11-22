"""Compare completion estimates to fresh viewers on three held-out dashboard designs."""

import json
from pathlib import Path

import numpy as np


def automatic_times():
    pixels = json.loads(Path("pixels.json").read_text())
    times = {key: [row[key] for row in pixels] for key in pixels[0]}
    for model in ("q2", "q9", "q9_revised"):
        records = [
            json.loads(line) for line in Path(model + ".jsonl").read_text().splitlines()
        ]
        modes = ("revised",) if model == "q9_revised" else ("prefix", "reference")
        assert len(records) == 6 * len(modes)
        for mode in modes:
            group = [row for row in records if row["mode"] == mode]
            assert [row["video"] for row in group] == list(range(1, 7))
            key = "q9_revised" if model == "q9_revised" else model + "_" + mode
            times[key] = [row["frame"] for row in group]
    # A missing stop means the rule never fired before the 5.6 s cutoff.
    return {
        key: np.array([168 if f is None else f for f in frames]) / 30
        for key, frames in times.items()
    }


def score():
    taps = np.loadtxt("results.csv", delimiter=",", skiprows=1) / 1000
    assert taps.shape == (19, 6) and np.all(np.isfinite(taps))
    times = automatic_times()
    random = np.random.default_rng(2601)
    order = np.argsort(random.random((10000, len(taps))), axis=1)
    providers = taps[order[:, :4]]
    target = np.median(taps[order[:, 4:]], axis=1)
    report = {}

    def record(key, pred):
        errors = np.abs(pred - target)
        report[key] = {
            "mae_ms": float(1000 * np.mean(errors)),
            "by_dashboard_ms": (
                1000 * errors.reshape(-1, 3, 2).mean(axis=(0, 2))
            ).tolist(),
            "within_250ms": float(np.mean(errors <= 0.25)),
        }

    for size in (1, 3, 4):
        record(f"{size} votes on same clip", np.median(providers[:, :size], axis=1))

    designs = np.arange(6) // 2
    for method, predictions in times.items():
        record(method, predictions)
        for lag in (0.3, 0.5, 1.0):
            record(f"{method} + {lag}s", predictions + lag)
        for size in (1, 3):
            calibrated = np.empty_like(target)
            for fold in range(3):
                other = np.flatnonzero(designs != fold)
                # Rotate through raters so a 4-label fold uses four distinct people.
                who = (np.arange(4)[:, None] + np.arange(size)) % 4
                votes = providers[:, who, other[:, None]]
                lag = np.median(votes - predictions[other, None], axis=(1, 2))
                calibrated[:, designs == fold] = (
                    predictions[designs == fold] + lag[:, None]
                )
            record(f"{method} + {4 * size} votes on other designs", calibrated)
        if method in ("relative1000", "q9_prefix", "match95"):
            for teacher in ("q9_revised", "match95"):
                pred = predictions.copy()
                for fold in range(3):
                    train = designs != fold
                    correction = np.median(times[teacher][train] - predictions[train])
                    pred[~train] += correction
                for lag in (0, 0.5, 1.0):
                    record(f"{method} fit to {teacher} + {lag}s", pred + lag)

    details = {
        "median_taps_s": np.median(taps, axis=0).tolist(),
        "all_taps_median_s": float(np.median(taps)),
        "taps_by_2.4s": int(np.count_nonzero(taps <= 2.4)),
        "taps_at_or_after_match99": int(np.count_nonzero(taps >= times["match99"])),
        "taps_at_or_after_match95": int(np.count_nonzero(taps >= times["match95"])),
        "taps_after_trim": int(np.count_nonzero(taps > 5.6)),
        "median_tap_offset_from_match95_s": float(np.median(taps - times["match95"])),
        "median_tap_offset_from_match99_s": float(np.median(taps - times["match99"])),
        "automatic_s": {k: v.tolist() for k, v in times.items()},
        "scores": report,
    }
    Path("measurements.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n"
    )
    for key, scores in report.items():
        print(
            f"{key:46s} {scores['mae_ms']:6.0f} ms  {np.rint(scores['by_dashboard_ms']).astype(int)}"
        )


if __name__ == "__main__":
    score()
