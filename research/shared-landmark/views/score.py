"""Score a two-view packet and participant coordinates against a local SchellingData archive."""

import argparse
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from packet import BASE, cast, mesh, prepare, project, unproject


def raw_people(archive, model):
    pref = f"SchellingData/RawData/{model}_"
    files = sorted(
        n for n in archive.namelist() if n.startswith(pref) and n.endswith(".pid")
    )
    sets = [np.fromstring(archive.read(n), sep=" ", dtype=int) for n in files]
    return sets


def locate(f, p, xy, cam):
    depth = cast(f, p, xy)[:, 0].copy()
    depth[~np.isfinite(depth)] = np.nan
    return unproject(np.column_stack((xy, depth)), cam)


def visible(f, p, proj):
    nearest = cast(f, p, proj[:, :2])[:, 0]
    return np.abs(nearest - proj[:, 2]) <= 1e-5


def nearest_center(depth):
    ys, xs = np.nonzero(np.isfinite(depth))
    ix = ((xs - 150) ** 2 + (ys - 150) ** 2).argmin()
    return [int(xs[ix]), int(ys[ix])]


def metrics(xya, xyb, v, f, row, pa, pb, people):
    va = locate(f, pa, xya, row["a"])
    vb = locate(f, pb, xyb, row["b"])
    hit_a = np.isfinite(va[:, 0])
    hit_b = np.isfinite(vb[:, 0])
    hit = hit_a & hit_b
    gap = np.linalg.norm(va - vb, axis=1)
    a_in_b = project(va, row["b"])
    ok = visible(f, pb, a_in_b)
    err = np.linalg.norm(a_in_b[:, :2] - xyb, axis=1)
    strict = hit & ok & (err <= 10) & (gap <= 0.05)
    relaxed = hit & ok & (err <= 20) & (gap <= 0.10)
    out = {
        "hit_a": hit_a,
        "hit_b": hit_b,
        "both_hit": hit,
        "a_visible_in_b": ok,
        "gap_3d": gap,
        "error_px": err,
        "gap_le_005": gap <= 0.05,
        "gap_le_010": gap <= 0.10,
        "visible_le_10px": ok & hit & (err <= 10),
        "visible_le_20px": ok & hit & (err <= 20),
        "geometry": strict,
        "relaxed_geometry": relaxed,
    }
    first = v[[person[0] for person in people]]
    first_dists = np.linalg.norm(va[:, None, :] - first, axis=-1)
    all_dists = np.stack(
        [
            np.linalg.norm(va[:, None, :] - v[person], axis=-1).min(axis=-1)
            for person in people
        ],
        axis=1,
    )
    for r, name in [(0.05, "005"), (0.10, "010")]:
        for target, dists in [("first", first_dists), ("any", all_dists)]:
            field = f"{target}_{name}"
            share = (dists <= r).mean(axis=1)
            out[field] = share
            out["gated_" + field] = share * strict
            out["relaxed_gated_" + field] = share * relaxed
    return out


DISK_OFFSETS = np.array(
    [(x, y) for y in range(-10, 11) for x in range(-10, 11) if x * x + y * y <= 100]
)


def common_tap_point(xy_a, xy_b, v, f, row, pa, pb):
    """Smallest maximum pixel displacement to a common visible surface sample.

    Search mesh vertices and surface intersections on the pixel lattice within
    10px of each endpoint. Selection uses only geometry.
    """
    candidates = [v]
    for xy, cam, p in [(xy_a, row["a"], pa), (xy_b, row["b"], pb)]:
        points = locate(f, p, xy + DISK_OFFSETS, cam)
        candidates.append(points[np.isfinite(points[:, 0])])
    points = np.vstack(candidates)
    ap = project(points, row["a"])
    bp = project(points, row["b"])
    distance = np.maximum(
        np.linalg.norm(ap[:, :2] - xy_a, axis=1),
        np.linalg.norm(bp[:, :2] - xy_b, axis=1),
    )
    use = distance <= 10 + 1e-8
    valid = visible(f, pa, ap[use]) & visible(f, pb, bp[use])
    best = np.min(distance[use][valid], initial=np.inf)
    return {f"tap_{r}px": bool(best <= r + 1e-8) for r in (3, 5, 10)}


def demo_match(xy_a, xy_b, row, depths):
    """Replay snapping, occlusion and 8-bit projected-coordinate lookup in the demo."""

    def nearby(xy, depth):
        pts = DISK_OFFSETS + np.asarray(xy, dtype=int)
        pts = pts[np.all((pts >= 0) & (pts < 300), axis=1)]
        return pts[np.isfinite(depth[pts[:, 1], pts[:, 0]])]

    anchors = []
    for xy, depth in zip((xy_a, xy_b), depths):
        opts = nearby(xy, depth)
        if not len(opts):
            return False
        anchors.append(opts[np.argmin(((opts - xy) ** 2).sum(axis=1))])
    pts = nearby(anchors[0], depths[0])
    hit = unproject(np.column_stack((pts, depths[0][pts[:, 1], pts[:, 0]])), row["a"])
    target = project(hit, row["b"])
    bx, by = np.rint(target[:, :2]).astype(int).T
    ok = depths[1][by, bx] - target[:, 2] <= row["b"]["scale"] * 0.015
    bxy = np.rint(target[:, :2] * 255 / 299) * 299 / 255
    return bool(np.any(ok & (((bxy - anchors[1]) ** 2).sum(axis=1) <= 100)))


def one(archive, row, answer):
    v, f = mesh(archive, row["model"])
    people = raw_people(archive, row["model"])
    assert people and all(len(s) and min(s) >= 0 and max(s) < len(v) for s in people)
    pa, pb = [prepare(v, f, row[k]) for k in ("a", "b")]
    depths = [cast(f, p)[:, :, 0] for p in (pa, pb)]
    guesses = {
        "center": ([150, 150], [150, 150]),
        "nearest_center": tuple(nearest_center(depth) for depth in depths),
    }
    guesses["observer"] = (answer["a"], answer["b"])
    first = [person[0] for person in people]
    ca, cb = pa[first, :3], pb[first, :3]
    common = visible(f, pa, ca) & visible(f, pb, cb)
    # Validate exact subpixel backprojection for all jointly visible listed vertices.
    for side, p, c in [("a", pa, ca), ("b", pb, cb)]:
        if common.any():
            rt = locate(f, p, c[common, :2], row[side])
            assert np.max(np.linalg.norm(rt - v[first][common], axis=-1)) < 1e-6
    n = len(guesses)
    xya = np.vstack(([pair[0] for pair in guesses.values()], np.rint(ca[common, :2])))
    xyb = np.vstack(([pair[1] for pair in guesses.values()], np.rint(cb[common, :2])))
    vals = metrics(xya, xyb, v, f, row, pa, pb, people)
    anchor = {
        "n_lists": len(people),
        "jointly_visible_first": int(common.sum()),
        "jointly_visible_fraction": common.mean(),
        "rounded_geometry_passes": int(vals["geometry"][n:].sum()),
    }
    out = {}
    for i, label in enumerate(guesses):
        out[label] = {
            k: t[i].item() if np.isfinite(t[i]) else None for k, t in vals.items()
        }
        out[label].update(common_tap_point(xya[i], xyb[i], v, f, row, pa, pb))
        out[label]["demo"] = demo_match(xya[i], xyb[i], row, depths)
    out.update(
        historical=anchor,
        item_id=row["item_id"],
        model=row["model"],
        block=row["block"],
    )
    return out


def read_responses(filename, rows):
    entries = [
        json.loads(line)
        for line in Path(filename).read_text().splitlines()
        if line.strip()
    ]
    assert [entry["item_id"] for entry in entries] == [
        row["item_id"] for row in rows
    ], "IDs or row order do not match packet"
    for entry in entries:
        assert set(entry) == {"item_id", "a", "b"}
        for side in ("a", "b"):
            assert len(entry[side]) == 2 and all(
                type(x) is int and 0 <= x < 300 for x in entry[side]
            )
    return entries


def summarize(rows):
    sums = defaultdict(int)
    for item in rows:
        for k, v in item["historical"].items():
            sums[k] += v
    sums["jointly_visible_fraction"] /= len(rows)
    sums["pooled_rounded_geometry_given_visible"] = (
        sums["rounded_geometry_passes"] / sums["jointly_visible_first"]
    )
    out = {"objects": len(rows), "historical": dict(sums)}
    for name in ("center", "nearest_center", "observer"):
        stats = {}
        for key in rows[0][name]:
            arr = [r[name][key] for r in rows if r[name][key] is not None]
            if key in ("gap_3d", "error_px"):
                stats["median_" + key] = float(np.median(arr)) if arr else None
            else:
                stats[key] = float(np.mean(arr))
        out[name] = stats
    rng = np.random.default_rng(310821)
    samples = rng.integers(len(rows), size=(10000, len(rows)))
    intervals = {}
    for key in [
        "demo",
        "tap_10px",
        "geometry",
        "relaxed_geometry",
        "first_005",
        "first_010",
        "any_005",
        "any_010",
        "gated_first_005",
        "gated_first_010",
        "gated_any_005",
        "gated_any_010",
    ]:
        delta = np.array(
            [float(r["observer"][key]) - float(r["nearest_center"][key]) for r in rows]
        )
        lo, hi = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
        intervals[key] = {"difference": delta.mean(), "low": lo, "high": hi}
    out["observer_minus_nearest_center_paired_object_bootstrap"] = intervals
    accepted = np.array([r["observer"]["demo"] for r in rows], dtype=bool)
    split = {}
    if accepted.any() and (~accepted).any():
        for key in ["first_005", "first_010", "any_005", "any_010"]:
            scores = np.array([r["observer"][key] for r in rows])
            kept = scores[accepted]
            dropped = scores[~accepted]
            delta = rng.choice(kept, (10000, len(kept))).mean(axis=1) - rng.choice(
                dropped, (10000, len(dropped))
            ).mean(axis=1)
            low, high = np.quantile(delta, [0.025, 0.975])
            split[key] = {
                "accepted": kept.mean(),
                "rejected": dropped.mean(),
                "low": low,
                "high": high,
            }
    out["observer_history_by_demo_result"] = split
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--responses", type=Path, default=BASE / "responses.jsonl")
    args = parser.parse_args()
    rows = json.loads((args.packet / "manifest.json").read_text())["items"]
    entries = read_responses(args.responses, rows)
    with zipfile.ZipFile(args.archive) as archive:
        res = [one(archive, row, ans) for row, ans in zip(rows, entries)]
    details = args.packet / "scores.jsonl"
    details.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in res))
    print(json.dumps(summarize(res), indent=2, allow_nan=False))
