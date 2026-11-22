"""Measure semantic accuracy separately from surface consistency."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def rows(name):
    return {
        r["id"]: r
        for r in map(json.loads, Path(name + ".jsonl").read_text().splitlines())
    }


def clicks(label):
    return {k: (v["xy"][0] if v["xy"] else None) for k, v in rows(label).items()}


def load(code):
    g = dict(np.load("geometry/" + code + ".npz"))
    depth = g["depth"]
    y, x = np.nonzero(np.isfinite(depth))
    local = np.column_stack([x, y, depth[y, x]])
    g["surface"] = (local - g["t"]) @ np.linalg.inv(g["matrix"]).T
    g["pixels"] = local[:, :2]
    rgb = np.array(Image.open("images/" + code + ".png"))
    y, x = np.nonzero(rgb.min(axis=2) < 245)
    g["top"] = [float(x[y == y.min()].mean()), float(y.min())]
    g["center"] = [float(x.mean()), float(y.mean())]
    return g


def visible_in(surface, g):
    p = surface @ g["matrix"].T + g["t"]
    xy = np.rint(p[:, :2]).astype(int)
    depth = g["depth"]
    epsilon = 0.02 * float(g["diag"]) * np.linalg.norm(g["matrix"][0])
    hit = np.zeros(len(xy), bool)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            z = depth[xy[:, 1] + dy, xy[:, 0] + dx]
            hit |= np.abs(z - p[:, 2]) <= epsilon
    return p[:, :2], hit


def shared(a, b):
    p, hit_a = visible_in(a["surface"], b)
    q, hit_b = visible_in(b["surface"], a)
    surface = np.vstack([a["surface"][hit_a], b["surface"][hit_b]])
    xy_a = np.vstack([a["pixels"][hit_a], q[hit_b]])
    xy_b = np.vstack([p[hit_a], b["pixels"][hit_b]])
    return surface, xy_a, xy_b


def find(points, space, kp, diag):
    if any(x is None for x in points):
        return None
    xyz, xy_a, xy_b = space
    da = np.square(xy_a - points[0]).sum(axis=1)
    db = np.square(xy_b - points[1]).sum(axis=1)
    dist = np.maximum(da, db)
    k = dist.argmin()
    error = np.linalg.norm(xyz[k] - kp) / diag
    return {
        "residual": float(np.sqrt(dist[k]) / 310),
        "error": float(error),
        "xyz": xyz[k].tolist(),
    }


def pairs(ids, views, taps, matches):
    result = []
    for i, code in enumerate(ids):
        other = ids[(i + 4) % 24]
        a, b = views[code], views[other]
        space = shared(a, b)
        endpoints = {"reference": [a["pos"][5], b["pos"][5]]}
        for label in ["top", "center"]:
            endpoints[label] = [a[label], b[label]]
        for label in ["spout", "lid"]:
            endpoints[label] = [taps[label][code], taps[label][other]]
        if code in matches:
            assert matches[code]["other"] == other
            for k, v in matches[code]["clicks"].items():
                endpoints["roma_" + k] = v
        scores = {
            k: find(v, space, a["kp"][5], float(a["diag"]))
            for k, v in endpoints.items()
        }
        item = {
            "id": code,
            "other": other,
            "both_visible": bool(a["visible"][5] and b["visible"][5]),
            "scores": scores,
        }
        result.append(item)
    return result


def multiview(ids, views, spout):
    # Robust surface vote over all camera rays. No target visibility or landmark supplied.
    surface = np.vstack([views[k]["surface"][::20] for k in ids])
    total = np.zeros(len(surface))
    for code in ids:
        tap = spout[code]
        if tap is None:
            continue
        g = views[code]
        projected = surface @ g["matrix"][:2].T + g["t"][:2]
        total += np.exp(
            -np.square(projected - tap).sum(axis=1) / (2 * (310 * 0.05) ** 2)
        )
    return surface[total.argmax()], surface


def extreme(surface, direction):
    diagonal = np.linalg.norm(np.ptp(surface, axis=0))
    unit = direction / np.linalg.norm(direction)
    score = surface @ unit
    return surface[score >= score.max() - 0.01 * diagonal].mean(axis=0).tolist()


def main():
    taps = {label: clicks(label) for label in ["spout", "lid"]}
    matches = rows("matches") if Path("matches.jsonl").exists() else {}
    output = []
    summary = []
    cameras = {}
    surfaces = []
    for i in range(5):
        ids = [f"m{i}v{j:02}" for j in range(24)]
        views = {k: load(k) for k in ids}
        for k, g in views.items():
            fields = {name: g[name].tolist() for name in ["matrix", "t", "diag"]}
            fields["truth"] = g["kp"][5].tolist()
            xy = taps["spout"][k]
            if xy is not None:
                ds = np.square(g["pixels"] - xy).sum(axis=1)
                fields["single"] = g["surface"][ds.argmin()].tolist()
            cameras[k] = fields
        output.extend(pairs(ids, views, taps, matches))
        full, surface = multiview(ids, views, taps["spout"])
        summary.append(full.tolist())
        surfaces.append(surface)
    local = []
    aligned = []
    for i, surface in enumerate(surfaces):
        local.append(extreme(surface, np.array(summary[i])))
        common = np.median(np.delete(summary, i, axis=0), axis=0)
        aligned.append(extreme(surface, common))
    Path("surface.json").write_text(
        json.dumps(
            {
                "cameras": cameras,
                "pairs": output,
                "multiview": summary,
                "local": local,
                "aligned": aligned,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
