"""Does one more human tap improve a lab's estimate of cutout quality on this object?"""

import argparse
import csv
import gzip
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ci, identity


def records(files, apple):
    columns = ["dataset", "full_stem", "source", "row", "x", "y", "single_iou"]
    tables = []
    for path in files:
        with np.load(path) as data:
            keep = np.isin(data["source"], ["learned", "pc", "mobile"])
            tables.append({key: data[key][keep] for key in columns})
    d = {key: np.concatenate([t[key] for t in tables]) for key in columns}
    with gzip.open(apple, "rt") as file:
        apple_lookup = {}
        for r in csv.DictReader(file):
            if r["kind"] == "center":
                continue
            key = (r["dataset"], r["full_stem"], r["kind"], int(r["row_index"]))
            assert key not in apple_lookup
            apple_lookup[key] = r
    outcomes = []
    for i in range(len(d["row"])):
        source = "simulator" if d["source"][i] == "learned" else "human"
        row = apple_lookup[d["dataset"][i], d["full_stem"][i], source, d["row"][i]]
        assert int(row["x"]) == d["x"][i] and int(row["y"]) == d["y"][i]
        outcomes.append([float(row["iou"]), float(row["iou_if_background_largest"])])
    d["apple"], d["fallback"] = np.array(outcomes).T
    return d


def means(vals, k):
    if k == 1:
        return vals
    idx = np.array(list(itertools.combinations(range(len(vals)), k)))
    return vals[idx].mean(axis=1)


def predict(values, is_real, obj, group):
    # Equal weight for photos, then for objects in a photo.
    trials = []
    simulation = []
    groups = []
    for key in np.unique(obj):
        mask = obj == key
        groups.append(group[mask][0])
        trials.append(values[mask & is_real])
        sim = values[mask & ~is_real]
        assert len(sim) == 128
        simulation.append(sim.mean())
    groups = np.array(groups)
    nphotos = groups.max() + 1
    weights = 1 / np.bincount(groups)[groups]
    fold = np.arange(nphotos) % 5
    np.random.default_rng(85237).shuffle(fold)
    fold = fold[groups]

    count = np.array([len(v) for v in trials])
    real = np.array([v.mean() for v in trials])
    var = np.array([v.var(ddof=1) for v in trials])
    base = np.array(simulation)
    excess = (real - base) ** 2 - var / count

    def source(values):
        return np.bincount(groups, weights=values * weights)

    def average(values):
        return float(source(values).mean())

    old = var + excess
    output = {"real": average(real), "sim": average(base), "mse": average(old)}
    paired = values.min() < 0
    if paired:
        # For y=IoU(SAM)-IoU(Apple), a positive predicted delta selects SAM.
        original_choice = (base > 0) * real
        output["baseline_delta_over_apple"] = average(original_choice)
    for k in [1, 3]:
        frac = np.zeros_like(real)
        for id in range(5):
            tr = fold != id
            prior = max(0.0, np.average(excess[tr], weights=weights[tr]))
            error = np.average(var[tr], weights=weights[tr]) / k
            frac[~tr] = prior / (prior + error)
        updated = var + (1 - frac) ** 2 * excess + frac**2 * var / k
        info = {
            "taps": k,
            "weight": average(frac),
            "mse": average(updated),
            "mse_reduction": ci(source(old - updated)),
        }
        if paired:
            scores = []
            for forecast, history, w in zip(base, trials, frac):
                train = means(history, k)
                future = (history.sum() - k * train) / (len(history) - k)
                choice = forecast + w * (train - forecast) > 0
                scores.append((future * choice).mean())
            info["choice_delta_over_apple"] = average(scores)
            info["choice_gain_over_sim"] = ci(source(scores - original_choice))
        output[str(k)] = info
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sam", type=Path)
    ap.add_argument("apple", type=Path)
    ap.add_argument(
        "--keys", type=Path, default=Path(__file__).with_name("sources.csv")
    )
    args = ap.parse_args()
    data = records([args.sam / "base.npz", args.sam / "learned.npz"], args.apple)
    objects, photos = identity(data, args.keys)
    sam = data["single_iou"].astype(float)
    apple = data["apple"]
    fallback = data["fallback"]
    tasks = {
        "sam_failure": (sam < 0.5).astype(float),
        "sam": sam,
        "apple": apple,
        "apple_fallback": fallback,
        "engine": sam - apple,
        "engine_fallback": sam - fallback,
    }
    is_real = data["source"] != "learned"
    result = {k: predict(vals, is_real, objects, photos) for k, vals in tasks.items()}
    print(json.dumps(result, indent=2))
