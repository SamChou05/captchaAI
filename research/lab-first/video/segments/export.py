"""Export frozen measurements from the retained video-segments study. See README."""

import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

destination = Path(__file__).resolve().with_name("measurements.npz")
snapshot = Path(sys.argv[1]).resolve()
os.chdir(snapshot)
sys.path.insert(0, str(snapshot))
sys.dont_write_bytecode = True


def export_vsr():
    import analyze_vsr as vsr
    import vsr_select_fresh as selection

    models = np.load("vsr/models_vlm.npz")
    readers = selection.new_votes()
    data = {}
    # Hold-out and calibration arrays here were already fitted on distinct source folds.
    for tag, key, mask in [
        ("metrics", "both", vsr.nt >= 4),
        ("vlm", "vlm_and_metrics", vsr.subset & (vsr.nt >= 4)),
    ]:
        p, cal = models[key], models[key + "_cal"]
        _, groups = np.unique(vsr.groups[mask], return_inverse=True)
        values = {
            "group": groups,
            "fold": vsr.fold[mask],
            "total": vsr.nt[mask],
            "yes": vsr.at[mask],
            "early_total": vsr.n[mask],
            "early_yes": vsr.a[mask],
            "prior": p[mask],
        }
        controls = ["whole", "local"] if tag == "metrics" else ["qwen", "both"]
        for name in controls:
            values[name] = models[name][mask]
        for k in (1, 3):
            values[f"weight{k}"] = vsr.update(p, cal, k)[2][mask]
        if tag == "vlm":
            values["metrics_weight1"] = vsr.update(
                models["both"], models["both_cal"], 1
            )[2][mask]

        # For each winner ballot (no/yes), count whether the same person gave
        # no/yes/no ballot on the runner-up. This suffices to exclude that person.
        first, second = selection.choose(mask, p)
        assert np.array_equal(vsr.groups[first], vsr.groups[second])
        counts = np.zeros((len(first), 2, 3), dtype=int)
        for r, (i, j) in enumerate(zip(first, second)):
            for worker, vote in readers[i].items():
                counts[r, vote, readers[j].get(worker, 2)] += 1
        positions = np.flatnonzero(mask)
        values["winner"] = np.searchsorted(positions, first)
        values["runner"] = np.searchsorted(positions, second)
        values["joint"] = counts
        values["shared_weights"] = np.array(
            [selection.train(vsr.fold == (fold + 1) % 5, cal) for fold in range(5)]
        )
        data.update({f"{tag}_{name}": value for name, value in values.items()})

    cols = ["pool_id", "assignment_hash", "duration_min"]
    suites = defaultdict(list)
    for row in pq.read_table("vsr/assignments.parquet", columns=cols).to_pylist():
        if row["pool_id"] == "v7":
            suites[row["assignment_hash"]].append(row["duration_min"])
    assert all(len(set(times)) == 1 for times in suites.values())
    seconds = [t[0] * 60 / len(t) for t in suites.values() if len(t) == 15]
    data["timing_suites"] = len(seconds)
    data["timing_quantiles"] = np.quantile(seconds, [0, 0.25, 0.5, 0.75, 1])
    return data


def transfer_losses(x, y):
    """Repeat the compact transfer experiment, retaining MAE per test prompt."""
    import analyze_fetv as fetv

    features = np.column_stack(
        [x[:, 0], x[:, 1:6] @ np.arange(1, 6), x[:, 7], x[:, 12], x[:, 15]]
    )
    targets = np.stack([(y - 1) / 4, y <= 2], axis=-1)
    folds = np.repeat(np.arange(len(x) // 2) % 5, 2)
    errors = defaultdict(lambda: np.zeros(len(x)))
    rng = np.random.default_rng(156)
    for viewer in range(3):
        others = [r for r in range(3) if r != viewer]
        panel = targets[:, others].mean(1)
        for fold in range(5):
            test = folds == fold
            eligible = np.flatnonzero(~test)
            for _ in range(100):
                indices = rng.choice(eligible[::2], 64, replace=False) + rng.integers(
                    2, size=64
                )
                labels = targets[indices, rng.choice(others, 64)]
                base, extra = indices[:32], indices[32:]
                external = eligible[~np.isin(eligible // 2, extra // 2)]
                initial = labels[:32]
                own = fetv.predict(features[base], initial, features[extra])
                expert = fetv.predict(
                    features[external], panel[external], features[extra]
                )
                arms = [
                    ("initial32", features, base, initial),
                    ("identity32", features[:, :1], base, initial),
                    ("plus32human", features, indices, labels),
                    ("plus32auto", features, indices, np.vstack([initial, own])),
                    (
                        "plus32expert_auto",
                        features,
                        indices,
                        np.vstack([initial, expert]),
                    ),
                ]
                for name, design, rows, ratings in arms:
                    pred = fetv.predict(design[rows], ratings, design[test])
                    errors[name][test] += (
                        fetv.losses(targets[test, viewer], pred)[:, 0] / 300
                    )
    return {
        "transfer_" + name: arr.reshape(-1, 2).mean(1) for name, arr in errors.items()
    }


def export_fetv():
    import analyze_fetv as fetv

    x, y, _ = fetv.table()
    truth, predictions, _ = fetv.outfold(x, y)
    # Matched comparison against the stronger flow + generator baseline.
    flow = x.copy()
    flow[:, 1:9] = 0  # drop the five Qwen probabilities and three Kling scores
    _, reduced, _ = fetv.outfold(flow, y)
    assert np.allclose(reduced["all"], predictions["flow_and_identity"])
    for name in ["tap5", "tap2"]:
        predictions["flow_" + name] = reduced[name]
    # Aggregate over six ordered viewer pairs and both outputs of the same prompt.
    losses = {}
    for name in [
        "generator",
        "qwen_calibrated",
        "kling_calibrated",
        "flow_and_identity",
        "all",
        "tap5",
        "tap2",
        "flow_tap5",
        "flow_tap2",
    ]:
        errors = fetv.losses(truth, predictions[name])
        losses["fetv_" + name] = errors.mean(0).reshape(-1, 2, 4).mean(1)
    return {**losses, **transfer_losses(x, y)}


np.savez_compressed(destination, **export_vsr(), **export_fetv())
