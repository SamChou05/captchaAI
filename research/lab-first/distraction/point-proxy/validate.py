"""Compare center, uniform, depth and RClicks against real first clicks on COCO-MVal."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import fftconvolve
from scipy.spatial.distance import cdist

from sample import SIDE, component, receiver, reference_region, source_object

METHODS = ("center", "uniform", "depth", "learned")
RADII = (2, 5, 10)
OFFSETS = np.arange(1 - SIDE, SIDE) * (100 / SIDE)
DISTANCE = np.hypot(OFFSETS[:, None], OFFSETS[None, :])


def first_clicks(path):
    result = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "COCO" and row["click_type"] == "first":
                xywh = [int(row[k]) for k in ("x", "y", "w", "h")]
                assert row["device"] in ("mobile", "pc")
                result[row["full_stem"]].append((*xywh, row["device"] == "mobile"))
    return result


def depth(region):
    return cv2.distanceTransform(np.pad(region.astype("uint8"), 1), cv2.DIST_L2, 5)[
        1:-1, 1:-1
    ]


def geometry(region):
    edge = any(a.any() for a in (region[0], region[-1], region[:, 0], region[:, -1]))
    return [region.sum(), depth(region).max(), edge]


def score_record(stem, clicks, mask, p):
    x, y, widths, heights, mobile = np.array(clicks).T
    h, w = mask.shape
    assert (widths == w).all() and (heights == h).all()
    out_of_bounds = (x < 0) | (x >= w) | (y < 0) | (y >= h)
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    xy = np.stack(((x + 0.5) / w, (y + 0.5) / h), axis=-1)
    region, center, core = reference_region(mask)
    assert np.isclose(p.sum(), 1) and not p[~region].any()
    gx, gy = (xy * SIDE).astype(int).T
    inside = region[gy, gx]
    area, thickness, edge = geometry(region)
    dist = np.linalg.norm(xy - center, axis=1) * 100
    source = {
        "stem": stem,
        "area": area,
        "thickness": thickness,
        "edge": edge,
        "mobile": mobile,
        "missed": ~mask[y, x],
        "out_of_bounds": out_of_bounds,
        "outside": ~inside,
        "distance": dist,
        "outside_core": ~core[y, x],
    }
    scores = {}
    # Expected distance to an observed click minus half expected distance
    # between two independent draws. Score each distribution exactly.
    grid_y, grid_x = np.nonzero(region)
    points = (np.column_stack((grid_x, grid_y)) + 0.5) / SIDE
    px, py = (points * [w, h]).astype(int).T
    dist_to_click = 100 * cdist(points, xy)
    dist_to_center = 100 * np.linalg.norm(points - center, axis=1)
    near_another = 100 * cdist(xy, xy) <= 5
    targets = (near_another.sum(axis=1) - 1) / (len(xy) - 1)
    scores["real_window_hit"] = targets.mean()
    for radius in RADII:
        scores["real_miss_" + str(radius)] = (dist > radius).mean()
    scores["real_miss_native"] = source["missed"].mean()
    scores["real_miss_core"] = source["outside_core"].mean()
    is_mobile = mobile.astype(bool)
    scores["mobile_miss_native"] = source["missed"][is_mobile].mean()
    scores["mobile_miss_core"] = source["outside_core"][is_mobile].mean()
    scores["mobile_miss_2"] = (dist[is_mobile] > 2).mean()
    scores["mobile_miss_5"] = (dist[is_mobile] > 5).mean()
    scores["real_outside_component"] = source["outside"].mean()
    maps = {"uniform": region, "depth": depth(region), "learned": p}
    for name in METHODS:
        if name == "center":
            energy = dist
            hit = (dist <= 5).astype(float)
            tails = [0] * len(RADII)
            scores[name + "_miss_core"] = 0.0
        else:
            prob = maps[name].astype(float)
            prob /= prob.sum()
            pair = (prob * fftconvolve(prob, DISTANCE, mode="same")).sum()
            mass = prob[region]
            energy = mass @ dist_to_click - pair / 2
            tails = [mass[dist_to_center > radius].sum() for radius in RADII]
            hit = mass @ (dist_to_click <= 5)
            scores[name + "_miss_core"] = mass @ ~core[py, px]
        scores[name + "_energy"] = energy.mean()
        scores[name + "_energy_mobile"] = energy[is_mobile].mean()
        scores[name + "_energy_inside"] = (
            energy[inside].mean() if inside.any() else np.nan
        )
        for radius, tail in zip(RADII, tails):
            scores[name + "_miss_" + str(radius)] = tail
        scores[name + "_window_hit"] = hit.mean()
        # Window center is one actual click. Each distinct click on that object
        # supplies the held-out binary event. Average over all ordered pairs.
        scores[name + "_brier"] = (
            targets * (1 - hit) ** 2 + (1 - targets) * hit**2
        ).mean()
    source["metrics"] = scores
    return source


def human_stats(raw, choose):
    records = [r for r, flag in zip(raw, choose) if flag]
    cols = ("distance", "mobile", "missed", "outside", "outside_core")
    dist, mobile, missed, outside, core_miss = [
        np.concatenate([r[c] for r in records]) for c in cols
    ]
    out_of_bounds = np.concatenate([r["out_of_bounds"] for r in records])
    stats = {}
    for group, k in [
        ("all", mobile >= 0),
        ("pc", mobile == 0),
        ("mobile", mobile == 1),
        ("inside_grid_component", ~outside),
        ("inside_native", ~missed),
    ]:
        stats[group] = {
            "clicks": int(k.sum()),
            "missed_native": int(missed[k].sum()),
            "out_of_bounds": int(out_of_bounds[k].sum()),
            "missed_native_before_clipping": int((missed[k] | out_of_bounds[k]).sum()),
            "outside_component": int(outside[k].sum()),
            "missed_core": int(core_miss[k].sum()),
            "median_pp": float(np.median(dist[k])),
            "p90_pp": float(np.percentile(dist[k], 90)),
            "missed_disks": {r: int((dist[k] > r).sum()) for r in RADII},
        }
    return stats


def fried_stats(folder, samples):
    d = receiver(folder)
    with np.load(samples) as f:
        q = dict(f)
    for key in ("id", "row", "worker", "valid"):
        np.testing.assert_array_equal(q[key], d[key])
    ok = q["valid"]
    dims = []
    result = {
        "rows": len(ok),
        "marked": int(ok.sum()),
        "photos": len(set(q["id"])),
        "workers": len(set(q["worker"])),
        "marked_workers": len(set(q["worker"][ok])),
    }
    regions = []
    for i in np.flatnonzero(ok):
        s = component(d["mask"][i], [d["x"][i], d["y"][i]])
        dims.append(geometry(s))
        regions.append(s)
    regions = np.stack(regions)
    centers = np.column_stack([d[k][ok] for k in ("x", "y")])
    for name, prefix in [("learned", ""), ("uniform", "uniform_")]:
        points = np.stack([q[prefix + k] for k in ("x", "y")], axis=-1)
        assert points.shape == (len(ok), 32, 2) and np.isnan(points[~ok]).all()
        assert ((points[ok] > 0) & (points[ok] < 1)).all()
        grid = (points[ok] * SIDE).astype(int)
        assert regions[np.arange(ok.sum())[:, None], grid[:, :, 1], grid[:, :, 0]].all()
        dist = 100 * np.linalg.norm(points[ok] - centers[:, None, :], axis=-1)
        result[name] = {
            "draws": dist.size,
            "median_pp": float(np.median(dist)),
            "p90_pp": float(np.percentile(dist, 90)),
            "missed_disks": {r: int((dist > r).sum()) for r in RADII},
        }
    return np.array(dims), result


def match_weights(data, fried):
    # Geometry-only analogues. Exact border contact and max factor two
    # on both region area and grid inradius. Share each mark's weight
    # equally among up to five nearest objects, retaining distance ties.
    weights = np.zeros(len(data))
    covered = 0
    for area, width, border in fried:
        rel = np.log2(data[:, :2] / [area, width])
        allowed = (np.abs(rel).max(axis=1) <= 1) & (data[:, 2] == border)
        if not allowed.any():
            continue
        sqdist = (rel**2).sum(axis=1)
        closest = np.sort(sqdist[allowed])[:5]
        selected = allowed & (sqdist <= closest[-1])
        covered += 1
        weights[selected] += 1 / selected.sum()
    return weights, covered


def summarize(raw, weights):
    # Bootstrap entire original COCO photos. Keep local matching weights
    # fixed in the geometry-standardized descriptive analysis.
    ix = np.flatnonzero(weights)
    records = [raw[i] for i in ix]
    w = weights[ix]
    groups, codes = np.unique(
        [a["stem"].split("_")[-1] for a in records], return_inverse=True
    )
    values = {
        k: np.array([r["metrics"][k] for r in records]) for k in records[0]["metrics"]
    }
    metrics = {}
    for k, v in values.items():
        valid = np.isfinite(v)
        metrics[k] = float(np.average(v[valid], weights=w[valid]))
    rng = np.random.default_rng(889)
    sample = rng.integers(len(groups), size=(2000, len(groups)))
    cluster_weights = np.bincount(codes, weights=w)
    denominator = cluster_weights[sample].sum(axis=1)
    intervals = {}
    for metric in ["energy", "energy_mobile", "brier", "miss_core", "miss_5"]:
        references = (
            ["real", "mobile"]
            if metric.startswith("miss")
            else ["center", "uniform", "depth"]
        )
        for base in references:
            delta = values["learned_" + metric] - values[base + "_" + metric]
            clusters = np.bincount(codes, weights=delta * w)
            means = clusters[sample].sum(axis=1) / denominator
            intervals["learned_minus_" + base + "_" + metric] = np.percentile(
                means, [2.5, 97.5]
            ).tolist()
    return {
        "objects": len(ix),
        "source_images": len(groups),
        "effective_images": float(
            cluster_weights.sum() ** 2 / (cluster_weights**2).sum()
        ),
        "means": metrics,
        "paired_ci95": intervals,
    }


def run(args):
    clicks = first_clicks(args.clicks)
    raw = []
    with np.load(args.densities) as ps:
        assert len(clicks) == 800 and set(clicks) == set(ps.files)
        for stem in sorted(clicks):
            mask = source_object(args.coco / "gt" / (stem + ".png"))
            raw.append(score_record(stem, clicks[stem], mask, ps[stem]))
    assert sum(len(r["distance"]) for r in raw) == 38097
    geo = np.array([[r[k] for k in ("area", "thickness", "edge")] for r in raw])
    fried, fried_summary = fried_stats(args.fried, args.samples)
    areas = geo[:, 0] / SIDE**2
    fried_summary["area_median"] = float(np.median(fried[:, 0]) / SIDE**2)
    fried_summary["small"] = int((fried[:, 0] / SIDE**2 < 0.01).sum())
    fried_summary["border"] = int(fried[:, 2].sum())
    matched, count = match_weights(geo, fried)
    report = {
        "fried": fried_summary,
        "geometry_matches": count,
        "coco_area_median": float(np.median(areas)),
        "coco_border": int(geo[:, 2].sum()),
    }
    for title, select in [("all", areas > 0), ("below_one_percent", areas < 0.01)]:
        report[title] = summarize(raw, select)
        report[title]["real_counts"] = human_stats(raw, select)
    report["matched"] = summarize(raw, matched)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clicks", type=Path)
    ap.add_argument("coco", type=Path)
    ap.add_argument("densities", type=Path)
    ap.add_argument("fried", type=Path)
    ap.add_argument("samples", type=Path)
    cv2.setNumThreads(1)
    print(json.dumps(run(ap.parse_args()), indent=2, allow_nan=False))
