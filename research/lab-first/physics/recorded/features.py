"""Image-only descriptors of the publicly released clips."""

import json
from pathlib import Path

import numpy as np


def frames(uid):
    path = Path("frames") / f"{uid}.npy"
    return (
        np.load(path if path.exists() else Path("..") / path)[::2].astype(np.float32)
        / 255
    )


def describe(frames):
    video = frames.mean(axis=-1)
    detail = np.abs(np.diff(video, axis=1))
    color = np.max(frames, axis=-1) - np.min(frames, axis=-1)
    static = [
        video.mean(),
        video.std(),
        (video < 0.02).mean(),
        (video > 0.98).mean(),
        color.mean(),
        color.std(),
        detail.mean(),
        detail.std(),
    ]
    if len(video) < 2:
        return static
    delta = np.abs(np.diff(video, axis=0))
    speed = delta.mean(axis=(1, 2))
    return static + [
        delta.mean(),
        delta.std(),
        (delta < 0.004).mean(),
        (delta > 0.08).mean(),
        speed[0],
        speed[-1],
        speed.max(),
        speed.min(),
        np.std(video.mean(axis=(1, 2))),
        np.std(detail.mean(axis=(1, 2))),
        np.abs(np.diff(video, n=2, axis=0)).mean(),
    ]


def distances(clip, real):
    """Negative discrepancies, with larger values indicating closer match."""
    diff = np.abs(clip - real).mean(axis=-1)
    # A fixed spatial mask from reference motion, weighting changing regions.
    mask = np.ptp(real, axis=0).mean(axis=-1)
    return [
        -diff[1:].mean(),
        -np.average(diff[1:].mean(axis=0), weights=mask),
        -np.average(diff[-1], weights=mask),
    ]


if __name__ == "__main__":
    rows = {}
    for rid, a, b in json.loads(Path("cases.json").read_text()):
        ref = frames(rid)
        for uid in [rid, a, b]:
            if uid in rows:
                continue
            img = ref if uid == rid else frames(uid)
            rows[uid] = {
                "first_frame": describe(img[:1]),
                "first_quarter": describe(img[:3]),
                "full": describe(img),
                "reference": distances(img, ref),
            }
    with open("descriptors.json", "w") as f:
        json.dump(rows, f, default=float)
