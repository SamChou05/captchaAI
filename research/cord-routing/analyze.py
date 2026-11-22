"""Measure downstream route quality of point and short-stroke cues on HANDLOOM."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FRESH, TEST, arc, get, lookup, sample, waypoints
from route import assess, candidates, central, midstroke, pick, resample


def point_errors(path, point):
    mid = sample(path, arc(path)[-1] / 2)
    distance = np.linalg.norm(central(path) - point, axis=1).min()
    return {
        "exact_midpoint_px": np.linalg.norm(point - mid),
        "middle_band_px": distance,
        "within12px": int(distance <= 12),
        "within24px": int(distance <= 24),
        "anywhere_px": np.linalg.norm(resample(path, 1) - point, axis=1).min(),
    }


def measure(i, point, rng):
    _, truth = get(i)
    length = arc(truth)[-1]
    routes = candidates(lookup(i, "fwd"), lookup(i, "back"))
    prior = routes[0]["path"]
    midpoint = sample(truth, length / 2)
    hints = {
        "codex": point,
        "half": midpoint,
        "reference_40pct": sample(truth, 0.4 * length),
        "reference_60pct": sample(truth, 0.6 * length),
        "chord": (truth[0] + truth[-1]) / 2,
    }
    # Score the same paths for every hint. No reference score enters pick().
    scored = {id(c): assess(c["path"], truth) for c in routes}
    result = {"specialist": scored[id(routes[0])]}
    for name, pt in hints.items():
        result[name] = scored[id(pick(routes, pt))]
    result["best_ordered_in_pool"] = max(scored.values(), key=lambda r: r["ordered_12"])
    # Test the effect of an approximate point and 6px noise with 100 draws.
    points = sample(truth, length * rng.uniform(0.35, 0.65, 100)) + rng.normal(
        0, 6, (100, 2)
    )
    selections = [scored[id(pick(routes, pt))] for pt in points]
    result["approximate_noisy"] = {
        m: np.mean([c[m] for c in selections]) for m in selections[0]
    }
    for name in ("pseudo", "waypoint", "codex", "mid"):
        result[name + "_stroke"] = assess(midstroke(i, name), truth)
    localization = {
        "codex": point_errors(truth, point),
        "specialist_midpoint": point_errors(truth, sample(prior, arc(prior)[-1] / 2)),
    }
    return result, localization


def average(records):
    return {m: np.mean([r[m] for r in records]) for m in records[0]}


def bootstrap(first, second):
    # Paired bootstrap over photos after averaging their labeled chains.
    n = len(first)
    weights = np.random.default_rng(70391).multinomial(n, np.full(n, 1 / n), size=5000)
    out = {}
    for metric in first[0]:
        diff = np.array(
            [a[metric] - b[metric] for a, b in zip(first, second, strict=True)]
        )
        out[metric] = [diff.mean(), *np.quantile(weights @ diff / n, [0.025, 0.975])]
    return out


def report():
    clicks = waypoints()
    assert set(clicks) == set(FRESH) and len(FRESH) == 35
    photos = sorted({TEST[k] for k in FRESH})
    assert len(photos) == 29
    rng = np.random.default_rng(41206)
    items = {}
    local = {}
    for k, (_, point) in clicks.items():
        items[k], local[k] = measure(k, point, rng)
    methods = next(iter(items.values()))
    groups = {}
    for method in methods:
        groups[method] = [
            average([v[method] for k, v in items.items() if TEST[k] == photo])
            for photo in photos
        ]
    comparisons = [(m, "specialist") for m in methods if m != "specialist"]
    comparisons.extend(
        (m, "pseudo_stroke")
        for m in ("half", "codex", "mid_stroke", "waypoint_stroke", "codex_stroke")
    )
    comparisons.extend(
        [
            ("half", "codex"),
            ("approximate_noisy", "codex"),
            ("mid_stroke", "codex"),
            ("waypoint_stroke", "codex_stroke"),
            ("mid_stroke", "codex_stroke"),
        ]
    )
    differences = {}
    for a, b in comparisons:
        c = bootstrap(groups[a], groups[b])
        delta = np.array(
            [r[a]["ordered_12"] - r[b]["ordered_12"] for r in items.values()]
        )
        c["chains_win_tie_loss"] = [
            int((delta > 1e-8).sum()),
            int((np.abs(delta) <= 1e-8).sum()),
            int((delta < -1e-8).sum()),
        ]
        differences[f"{a} versus {b}"] = c
    location = {}
    for method in next(iter(local.values())):
        observations = [v[method] for v in local.values()]
        location[method] = {
            "median_exact_error_px": np.median(
                [r["exact_midpoint_px"] for r in observations]
            ),
            "median_band_error_px": np.median(
                [r["middle_band_px"] for r in observations]
            ),
            "n_within12": sum(r["within12px"] for r in observations),
            "n_within24": sum(r["within24px"] for r in observations),
        }
    return {
        "avg_per_photo": {k: average(v) for k, v in groups.items()},
        "avg_per_chain": {k: average([r[k] for r in items.values()]) for k in methods},
        "contrasts": differences,
        "points": location,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="print all metrics and comparisons"
    )
    args = parser.parse_args()
    r = report()
    if args.json:
        print(json.dumps(r, indent=2))
        return
    print("Photo-weighted means across 35 spans in 29 photographs")
    print(
        f"{'method':22s} {'ordered @12px':>14s} {'coverage @8px':>14s} {'error px':>10s}"
    )
    for name, means in r["avg_per_photo"].items():
        print(
            f"{name:22s} {means['ordered_12']:14.2%} {means['coverage_8']:14.2%} {means['mean_ordered_px']:10.2f}"
        )
    for method, summary in r["points"].items():
        print(
            f"{method}: {summary['n_within12']}/35 within 12px of central band, median error from exact midpoint {summary['median_exact_error_px']:.2f}px"
        )
    print("Paired differences in ordered @12px, percentage points and 95% intervals")
    for name in (
        "half versus specialist",
        "half versus codex",
        "mid_stroke versus pseudo_stroke",
        "mid_stroke versus codex_stroke",
    ):
        delta, lo, hi = r["contrasts"][name]["ordered_12"]
        print(f"{name}: {100 * delta:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")


if __name__ == "__main__":
    main()
