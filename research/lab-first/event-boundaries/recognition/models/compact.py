"""Archive sufficient per-view statistics and summarize the classifier runs."""

import argparse
import json

import numpy as np


def pack(path):
    d = dict(np.load(path + ".npz"))
    z = np.concatenate((d["logits"], d["uniform_logits"][:, None]), axis=1)
    assert z.shape == (261, 10, 400) and np.isfinite(z).all()
    # Use class ID as deterministic tie breaker, consistent with np.argmax.
    ranks = np.argsort(-z, axis=-1, kind="stable")[:, :, :5].astype(np.int16)
    z = z.astype(np.float64)
    exp = np.exp(z - z.max(-1, keepdims=True))
    p = exp / exp.sum(-1, keepdims=True)
    y = d["targets"][:, None, None]
    correct = ranks == y
    info = {k: d[k] for k in ("ids", "times", "targets")}
    np.savez_compressed(
        path + "_compact.npz",
        **info,
        top5=ranks,
        hit1=correct[:, :, 0],
        hit5=correct.any(-1),
        p_true=np.take_along_axis(p, y, axis=-1)[:, :, 0].astype("float32"),
        confidence=p.max(-1).astype("float32"),
        entropy=-(p * np.log(p)).sum(-1).astype("float32"),
    )


def audit(grid):
    n = len(grid["ids"])
    assert n == len(set(grid["sha256"])) == len(set(grid["ids"])) == 261
    assert np.array_equal(grid["annotated_frames"], grid["decoded_frames"])
    mid = grid["duration"] / 2
    times = grid["times"]
    complete = grid["duration"] >= 4
    assert complete.sum() == 258
    assert np.allclose(times[complete], mid[complete, None] + np.linspace(-2, 2, 9))
    assert np.allclose(
        grid["sample_times"][:, :9], times[:, :, None] + np.linspace(-0.5, 0.5, 16)
    )
    assert np.allclose(
        grid["sample_times"][complete, -1], mid[complete, None] + np.linspace(-2, 2, 16)
    )
    indices = grid["indices"]
    err = np.abs(grid["actual"] - grid["sample_times"])
    delta = np.max(abs(grid["pts_last"] + 1 / grid["fps"] - grid["duration"]))
    repeated = np.diff(indices, axis=2) == 0
    return {
        "n": n,
        "classes": len(set(grid["targets"])),
        "full_span": int(complete.sum()),
        "clamped_ids": grid["ids"][~complete].tolist(),
        "verified_decoded_frames": int(grid["decoded_frames"].sum()),
        "duration_range": [
            float(grid["duration"].min()),
            float(grid["duration"].max()),
        ],
        "max_duration_error_s": float(delta),
        "avg_sampling_error_s": float(err.mean()),
        "max_sampling_error_s": float(err.max()),
        "clips_with_repeat_in_narrow": int(repeated[:, :9].any((1, 2)).sum()),
        "clips_with_repeat_in_uniform": int(repeated[:, 9].any(1).sum()),
    }


def summarize(d, keep):
    result = {}
    for field in ["hit1", "hit5", "p_true"]:
        a = d[field][keep].astype("float64")
        result[field] = {
            "middle": float(a[:, 4].mean()),
            "uniform": float(a[:, 9].mean()),
            "average_narrow": float(a[:, :9].mean()),
            "by_center": a[:, :9].mean(0).tolist(),
        }
    return result


def report(name, grid):
    d = dict(np.load(name + "_compact.npz"))
    for k in ["ids", "times", "targets"]:
        assert np.array_equal(d[k], grid[k])
    assert np.all((d["top5"] >= 0) & (d["top5"] < 400))
    correct = d["top5"] == d["targets"][:, None, None]
    assert np.array_equal(correct[:, :, 0], d["hit1"]) and np.array_equal(
        correct.any(2), d["hit5"]
    )
    assert np.all(d["confidence"] >= d["p_true"])
    return {
        "all": summarize(d, np.ones(len(d["ids"]), dtype=bool)),
        "full_span": summarize(d, grid["duration"] >= 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    grid = dict(np.load("grid.npz"))
    out = {"grid": audit(grid)}
    for name in ["r3d", "mvit"]:
        if args.pack:
            pack(name)
        out[name] = report(name, grid)
    print(json.dumps(out, indent=2, allow_nan=False))
