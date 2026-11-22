"""Score the information remaining after reducing a human correction to one arrow."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def outcomes(row, peers):
    grid = np.array(list(row["grid"])).reshape(8, 4)
    valid = grid != "-"
    success = grid == "1"
    direction = int(row["direction"])
    others = [int(p["direction"]) for p in peers if p != row]
    available = valid.any(axis=1)
    winning = success.any(axis=1)
    k = int(success.sum())
    n = int(valid.sum())
    calls = min(n, 4)
    random_legal = 1 - math.comb(n - k, calls) / math.comb(n, calls)
    peer = winning[others].mean() if others else np.nan
    metrics = {
        "exact_second_success": int(row["second_success"]),
        "human_ray_success": winning[direction],
        "random_four_legal_success": random_legal,
        "uniform_ray_success": winning.mean(),
        "uniform_legal_ray_success": winning[available].mean()
        if available.any()
        else 0,
        "peer_ray_success": peer,
        "any_grid_success": winning.any(),
        "human_minus_random_four": float(winning[direction]) - random_legal,
        "human_minus_peer": float(winning[direction]) - peer,
    }
    if row["stage"] == "Validation":
        arrow = row["model_arrow"]
        assert (arrow is not None) == winning.any()
        model = bool(arrow is not None and winning[arrow])
        metrics["model_ray_success"] = model
        metrics["human_minus_model"] = float(winning[direction]) - model
        metrics["human_only"] = winning[direction] and not model
    return metrics


def report(rows):
    peers = defaultdict(list)
    for r in rows:
        peers[r["room"], r["tool"]].append(r)
    grouped = defaultdict(list)
    for r in rows:
        score = outcomes(r, peers[r["room"], r["tool"]])
        grouped[r["room"]].append(score)
    result = {
        "episodes": len(rows),
        "layouts": len(grouped),
        "median_seconds_between_placements": np.median(
            [float(r["delta_ms"]) / 1000 for r in rows]
        ),
    }
    for k in score:
        rooms = [np.array([r[k] for r in entries]) for entries in grouped.values()]
        rooms = [x[np.isfinite(x)] for x in rooms if np.any(np.isfinite(x))]
        means = np.array([x.mean() for x in rooms])
        totals = np.array([x.sum() for x in rooms])
        counts = np.array([len(x) for x in rooms])
        vals = {
            "episode_mean": totals.sum() / counts.sum(),
            "layout_mean": means.mean(),
            "n": int(counts.sum()),
        }
        if k.startswith("human_minus"):
            rng = np.random.default_rng(2026)
            ds = rng.integers(len(rooms), size=(10000, len(rooms)))
            boot = totals[ds].sum(axis=1) / counts[ds].sum(axis=1)
            vals["episode_mean_95pct"] = np.quantile(boot, [0.025, 0.975]).tolist()
            vals["layout_mean_95pct"] = np.quantile(
                means[ds].mean(axis=1), [0.025, 0.975]
            ).tolist()
        result[k] = vals
    return result


if __name__ == "__main__":
    with Path(__file__).with_name("placements.csv").open() as f:
        rows = list(csv.DictReader(f))
    compass = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    with Path(__file__).with_name("model-directions.csv").open() as f:
        choices = {
            r["first_line"]: compass.index(r["direction"]) for r in csv.DictReader(f)
        }
    assert len(choices) == 62
    for r in rows:
        if r["stage"] == "Validation":
            r["model_arrow"] = choices.get(r["first_line"])
    assert len(rows) == 441
    assert all(
        (r["second_success"] == "1") == (r["replay_second"] == "1") for r in rows
    )
    summary = {
        stage: report([r for r in rows if r["stage"] == stage])
        for stage in ["Original", "Validation"]
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
