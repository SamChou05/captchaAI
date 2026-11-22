"""Recompute summary errors from all per-object RClicks reference comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np


def rows(path):
    with path.open() as file:
        return {f"{r['dataset']}/{r['stem']}": r for r in map(json.loads, file)}


def verify_points(rows, metrics, paths):
    assert len(rows) == 150 and rows.keys() == metrics.keys()
    rng = np.random.default_rng(42)
    maps = np.load(paths) if paths else None
    if maps is not None:
        assert set(maps.files) == rows.keys()
    for key, row in rows.items():
        coords = np.array(row["points"])
        info = metrics[key]
        w, h = info["width"], info["height"]
        assert coords.shape == (128, 2) and coords.dtype.kind == "i"
        assert (coords >= 0).all() and (coords < [w, h]).all()
        if maps is not None:
            p = maps[key].astype(np.float64)
            assert p.shape == (h, w) and np.isclose(p.sum(), 1)
            p /= p.sum()
            samples = rng.choice(p.size, size=128, p=p.ravel())
            y, x = np.unravel_index(samples, p.shape)
            assert np.array_equal(np.column_stack((x, y)), coords)
            mode_y, mode_x = np.unravel_index(p.argmax(), p.shape)
            assert [mode_x, mode_y] == info["mode"]
            mean = [p.sum(0) @ np.arange(w), p.sum(1) @ np.arange(h)]
            np.testing.assert_allclose(mean, info["mean"])
    if maps is not None:
        maps.close()


def summary(data):
    out = {}
    for d in ["GrabCut", "Berkeley"]:
        group = [r for r in data.values() if r["dataset"] == d]
        out[d] = {
            "objects": len(group),
            "human_first_clicks": sum(x["human_clicks"] for x in group),
        }
        for metric in ("nss", "pde"):
            x = np.array([r[metric] for r in group])
            y = np.array([r["published_" + metric] for r in group])
            delta = abs(x - y)
            out[d][metric] = {
                "measured": x.mean(),
                "published": y.mean(),
                "mean_abs_error": delta.mean(),
                "max_abs_error": delta.max(),
                "max_relative_error": (delta / abs(y)).max(),
                "correlation": np.corrcoef(x, y)[0, 1],
            }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument(
        "--maps",
        type=Path,
        help="Also check all draws against local foreground distributions",
    )
    args = ap.parse_args()
    points = rows(args.dir / "points.jsonl")
    metrics = rows(args.dir / "metrics.jsonl")
    verify_points(points, metrics, args.maps)
    print(json.dumps(summary(metrics), indent=2, allow_nan=False))
