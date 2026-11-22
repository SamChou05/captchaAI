"""Quantify door trajectory error before and after an idealized hinge correction."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ANGLE = np.deg2rad(np.arange(91))
UP = np.array([0.0, 1.0, 0.0])


def path(point, axis, pivot):
    pos = np.array(point) - pivot
    return pivot + Rotation.from_rotvec(ANGLE[:, None] * axis).apply(pos)


def case(row, point):
    axis = np.array(row["axis"])
    if np.isclose(row["lo"], 0) and row["hi"] >= ANGLE[-1] - 1e-5:
        pass
    elif np.isclose(row["hi"], 0) and row["lo"] <= -ANGLE[-1] + 1e-5:
        axis = -axis
    else:
        return None
    pivot = np.array(row["origin"])
    actual = path(point, axis, pivot)
    truth = np.cross(axis, actual - pivot)
    result = []
    for sign in [1, -1]:
        for item in row["poses"]:
            axis_hat = UP * np.sign(item["rotation"]) * sign
            center = np.array(item["pivot"])
            approx = path(point, axis_hat, center)
            delta = np.linalg.norm(actual - approx, axis=-1) / row["width"]
            # At each reference position, would a controller moving along
            # the guessed hinge's tangent still move the true joint forward?
            force = np.cross(axis_hat, actual - center)
            positive = np.sum(force * truth, axis=-1) > 1e-10 * row["width"] ** 2
            valid = np.all(positive[:82])
            result.append(
                [
                    np.sqrt((delta[1:] ** 2).mean()),
                    delta[15],
                    delta[45],
                    delta[90],
                    float(valid),
                ]
            )
    return np.array(result)


def aggregate(points, rows):
    groups = np.array([r["asset"] for r in rows])
    ids, idx = np.unique(groups, return_inverse=True)
    n = len(ids)
    arm_scores = defaultdict(list)
    hits = defaultdict(int)
    defaults = [r for r in rows if r["cause"] == "default"]
    views = [
        name
        for name in ("flat", "texture")
        if defaults and all(name in r.get("reader", {}) for r in defaults)
    ]
    for r, choices in zip(rows, points):
        auto = r["pred"]
        arms = {
            "geometry": auto,
            "reference_side": r["key"],
            "best_of_two": choices[:2, 0].argmin(),
            "best_of_four": choices[:, 0].argmin(),
            "change_fallback": (1 - auto if r["cause"] == "default" else auto),
        }
        for view in views:
            arms["review_uncued_" + view] = (
                r["reader"][view] if r["cause"] == "default" else auto
            )
        for arm, j in arms.items():
            arm_scores[arm].append(choices[j])
            hits[arm] += int(j % 2 == r["key"])
    output = {
        "doors": len(rows),
        "objects": n,
        "wrong_side": sum(r["key"] != r["pred"] for r in rows),
    }
    shape_by_id = {r["asset"]: r["geometry_hash"] for r in rows}
    shapes, group_index = np.unique([shape_by_id[i] for i in ids], return_inverse=True)
    output["unique_part_bounds"] = len(shapes)
    cluster_sizes = np.bincount(group_index)
    draw = np.random.default_rng(337).integers(len(shapes), size=(5000, len(shapes)))
    draw_sizes = cluster_sizes[draw].sum(1)
    names = ["rms", "at15", "at45", "at90", "positive_tangent"]
    by_group = {}
    for arm, values in arm_scores.items():
        vals = np.array(values)
        summary = np.stack([vals[idx == j].mean(axis=0) for j in range(n)])
        by_group[arm] = summary
        output[arm] = {
            "hinge_hits": hits[arm],
            "by_object": dict(zip(names, summary.mean(0))),
            "by_door": dict(zip(names, vals.mean(0))),
            "positive_tangent_doors": int(vals[:, -1].sum()),
        }
    baseline = by_group["change_fallback"][:, 0]
    for arm, values in by_group.items():
        gain = baseline - values[:, 0]
        by_shape = np.bincount(group_index, weights=gain)
        interval = np.percentile(by_shape[draw].sum(1) / draw_sizes, [2.5, 97.5])
        output[arm]["rms_reduction_vs_calibrated"] = [gain.mean(), *interval]
    return output


def run(data):
    records = defaultdict(list)
    for r in data:
        center = case(r, r["center"])
        if center is None:
            continue
        records["panel"].append((center, r))
        kind = "room_door" if r["category"] == "door" else "cabinet_or_fridge"
        records[kind].append((center, r))
        if r["handle"]:
            handle = case(r, r["handle"])
            records["handle"].append((handle, r))
            records[kind + "_handle"].append((handle, r))
        if r["cause"] == "default":
            records["uncued"].append((center, r))
        else:
            records["cued"].append((center, r))
    return {key: aggregate(*zip(*vals)) for key, vals in records.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument(
        "--exclude", type=Path, help="exclude objects matching geometry in this sample"
    )
    args = ap.parse_args()
    data = json.loads(args.data.read_text())
    if args.exclude:
        seen = {r["geometry_hash"] for r in json.loads(args.exclude.read_text())}
        data = [r for r in data if r["geometry_hash"] not in seen]
    out = run(data)
    print(json.dumps(out, indent=2))
