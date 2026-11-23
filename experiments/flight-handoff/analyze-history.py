"""Analyze paired, full-trip outcomes from the frozen flight history experiment."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random


SEEDS = (7, 17, 27)
TRIPS = tuple(range(61001, 61073))
DRAWS = 10000
BOOTSTRAP_SEED = 19031
ENDS = {"submitted", "environment-ended-during-decision", "environment-ended-during-action",
        "invalid-action", "ui-action-timeout", "repeated-no-op", "action-budget"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    return sha256(path.read_bytes()).hexdigest()


def policy(arm, seed):
    if arm == "base":
        return arm
    method, _, history = arm.partition("/")
    name = f"{method}-{seed}"
    return name + "-local-history" if history == "local" else name


def read_inputs(directory):
    def read(name):
        return json.loads((directory / name).read_text())

    design, fits = read("design.json"), read("fits.json")
    require(design["fitSeeds"] == list(SEEDS), "Unexpected training seeds")
    goals = dict(design["goalsSha256ByTrip"])
    require(len(design["goalsSha256ByTrip"]) == len(TRIPS) and set(goals) == set(TRIPS)
            and len(set(goals.values())) == len(TRIPS), "Expected 72 different locked trip requests")
    arms = ("solo/full", "stitched/full", "local/full", "stitched/local", "local/local")
    expected = {"base"} | {policy(arm, seed) for arm in arms for seed in SEEDS}
    require(len(design["conditions"]) == len(expected)
            and {row["policy"] for row in design["conditions"]} == expected, "Incorrect evaluation conditions")
    require(set(fits) == {policy("local/full", s) for s in SEEDS}, "Missing or extra local fit")
    for seed in SEEDS:
        name = policy("local/full", seed)
        fit = fits[name]
        for key, target in {"adapter": name, "seed": seed, "examples": design["actionsPerFit"],
                            "updates": design["updates"], "examples_seen": design["exposures"],
                            "model_revision": design["studentRevision"]}.items():
            require(fit[key] == target, f"Mismatched {key} for {name}")
    rows = {name: {} for name in sorted(expected)}
    for row in read("scores.json"):
        name, trip, reward, end = row["policy"], row["trip"], row["rawReward"], row["end"]
        require(name in rows and type(trip) is int and trip in goals and trip not in rows[name],
                f"Unexpected or duplicate episode {name} {trip}")
        require(reward is None or (type(reward) in (int, float) and math.isfinite(reward)
                                   and -1 <= reward <= 1), "Invalid environment reward")
        timeout = row["episodeTimedOut"]
        require(type(timeout) is bool and end in ENDS, "Invalid episode termination")
        require((end != "submitted" and not timeout) or reward is not None, "Missing native terminal reward")
        require(type(row["exact"]) is bool and row["exact"] == (end == "submitted" and not timeout and reward == 1),
                "Exact success disagrees with native result")
        require(type(row["actions"]) is int and 1 <= row["actions"] <= design["actionBudget"],
                "Invalid decision count")
        rows[name][trip] = row
    for name, cases in rows.items():
        require(set(cases) == set(TRIPS), f"Incomplete evaluation for {name}")
    return design, fits, rows


def policy_summary(cases):
    total = len(cases)
    scores = list(cases.values())
    exact = sum(r["exact"] for r in scores)
    return {"trips": total, "exact": exact, "exactRate": exact / total,
            "episodeTimeouts": sum(r["episodeTimedOut"] for r in scores),
            "ends": dict(sorted(Counter(r["end"] for r in scores).items())),
            "actions": sum(r["actions"] for r in scores),
            "meanRewardWithUnfinishedMinusOne": sum(-1 if r["rawReward"] is None else r["rawReward"]
                                                   for r in scores) / total}


def paired_interval(fit_sums):
    # Draw requests; all three fits and both deployment interfaces on a request
    # travel together. This conditions on the actual fixed fits.
    n = len(fit_sums)
    denominator = n * len(SEEDS)
    rng = random.Random(BOOTSTRAP_SEED)
    resampled = sorted(sum(rng.choices(fit_sums, k=n)) / denominator for _ in range(DRAWS))
    return {"difference": sum(fit_sums) / denominator,
            "pairedTripPercentile95": [resampled[DRAWS // 40 - 1], resampled[DRAWS * 39 // 40 - 1]]}


def contrast(rows, left, right):
    per_fit, differences = {}, {t: 0 for t in TRIPS}
    for seed in SEEDS:
        a, b = rows[policy(left, seed)], rows[policy(right, seed)]
        wins = losses = both = 0
        for t in TRIPS:
            x, y = a[t]["exact"], b[t]["exact"]
            wins += x and not y
            losses += y and not x
            both += x and y
            differences[t] += x - y
        per_fit[str(seed)] = {"leftExact": both + wins, "rightExact": both + losses,
                              "leftOnly": wins, "rightOnly": losses, "both": both,
                              "neither": len(TRIPS) - both - wins - losses,
                              "difference": (wins - losses) / len(TRIPS)}
    per_trip = [differences[t] for t in TRIPS]
    return {"left": left, "right": right, "matchedFits": per_fit, **paired_interval(per_trip)}, per_trip


def analyze(directory, destination):
    design, fits, rows = read_inputs(directory)
    contrasts, trip_deltas = {}, {}
    pairs = {
        "joinedMinusFragmentFullDeployment": ("stitched/full", "local/full"),
        "joinedMinusFragmentLocalDeployment": ("stitched/local", "local/local"),
        "fragmentLocalMinusJoinedFull": ("local/local", "stitched/full"),
        "joinedFullMinusJoinedLocal": ("stitched/full", "stitched/local"),
        "fragmentFullMinusFragmentLocal": ("local/full", "local/local"),
        "joinedFullMinusWholeFull": ("stitched/full", "solo/full"),
        "wholeFullMinusBase": ("solo/full", "base"),
    }
    for name, (left, right) in pairs.items():
        contrasts[name], trip_deltas[name] = contrast(rows, left, right)
    primary, crossover = "joinedMinusFragmentFullDeployment", "joinedMinusFragmentLocalDeployment"
    interaction = paired_interval([a - b for a, b in zip(trip_deltas[primary], trip_deltas[crossover])])
    interaction["definition"] = "Joined minus fragment at full deployment minus joined minus fragment at local deployment"
    interaction["perSeedDifference"] = {s: result["difference"] - contrasts[crossover]["matchedFits"][s]["difference"]
                                       for s, result in contrasts[primary]["matchedFits"].items()}
    # The study lock contains hashes of the six archived control weights. Bind
    # the three new fits by the same convention as well as by training metrics.
    hashes = {name: sha_file(directory / "adapters" / name / "adapters.safetensors") for name in fits}
    report = {"design": design, "studyLockSha256": sha_file(directory / "design.json"),
              "newFits": fits, "newAdapterSha256": hashes, "trips": len(TRIPS), "evaluationEpisodes": len(rows) * len(TRIPS),
              "bootstrap": {"unit": "trip, averaging the same three matched fits", "draws": DRAWS,
                            "seed": BOOTSTRAP_SEED, "interval": "two-sided 95% percentile; conditional on the fitted seeds"},
              "perPolicy": {p: policy_summary(cases) for p, cases in rows.items()},
              "contrasts": contrasts, "fullMinusLocalTrainingContrastInteraction": interaction,
              "primaryLowerBoundAboveZero": contrasts[primary]["pairedTripPercentile95"][0] > 0}
    compact = [json.dumps(row, separators=(",", ":")) for cases in rows.values() for _, row in sorted(cases.items())]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "scores.jsonl.gz").write_bytes(gzip.compress(("\n".join(compact) + "\n").encode(), mtime=0))
    (destination / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    summary = analyze(args.directory, args.destination)
    print(json.dumps(summary["contrasts"]["joinedMinusFragmentFullDeployment"], indent=2))
