"""Frame-level, command-conditioned optical motion; never accesses human labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from extract import bases, fit, flow

from reversals import ROOT

OPP = {
    "left": "right",
    "forward": "backward",
    "camera_l": "camera_r",
    "camera_up": "camera_down",
}
OPP.update({v: k for k, v in OPP.copy().items()})
OFFSETS = np.arange(-21, 23)
SIDES = ["left", "right"]


def events(row):
    a = row["actions"]
    boundaries = []
    for i in range(2, len(a) - 1):
        if a[i] == OPP.get(a[i - 1]) and a[i - 2] == a[i - 1] and a[i + 1] == a[i]:
            assert a[i - 3] == a[i - 1] and a[i + 2] == a[i]
            boundaries.append((8 * i, a[i]))
    return boundaries


def signal(x, y, delta, token):
    points, uv, q = flow(x, y, delta)
    if q[0] < 6:
        return 0.0, 0.0, 0.0, q[0]
    if token in ("forward", "backward"):
        base, _ = bases(points)
        a, _, _ = fit(base[:, :, :6], uv)
        main = 0.5 * (a[1] + a[5]) * 0.55
        other = np.median(
            (uv * points).sum(1) / (np.linalg.norm(points, axis=1) + 0.01)
        )
        sign = 1 if token == "forward" else -1
    else:
        axis = 1 if token in ("camera_up", "camera_down") else 0
        main = np.median(uv[:, axis])
        other = np.mean(uv[:, axis])
        sign = 1 if token in ("left", "camera_l", "camera_up") else -1
    speed = np.median(np.linalg.norm(uv, axis=1))
    return sign * main, sign * other, speed, q[0]


def decode(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    frames = []
    try:
        while True:
            ok, x = cap.read()
            if not ok:
                break
            h, w = x.shape[:2]
            small = cv2.resize(
                x, (192, round(192 * h / w)), interpolation=cv2.INTER_AREA
            )
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    assert len(frames) == 184
    return frames


def process(args):
    cv2.setNumThreads(1)
    pair, side, path, ev = args
    frames = decode(path)
    out = []
    for b, token in ev:
        sums = []
        for t in b + OFFSETS:
            direct = signal(frames[t - 1], frames[t], 1, token)
            wide = signal(frames[t - 2], frames[t + 1], 3, token)
            sums.append([*direct, *wide])
        out.append((pair, side, b, token, sums))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT.parent / "worldreward")
    p.add_argument("--workers", type=int, default=7)
    opt = p.parse_args()
    trials = []
    with (opt.source / "manifest.jsonl").open() as f:
        for r in map(json.loads, f):
            if ev := events(r):
                for side in SIDES:
                    trials.append((r["pair_id"], side, opt.source / r[side], ev))
    values = []
    with ProcessPoolExecutor(opt.workers) as pool:
        for i, result in enumerate(pool.map(process, trials), 1):
            if i % 50 == 0:
                print(i, "of", len(trials), flush=True)
            values.extend(result)
    pair, side, frame, token, sig = map(np.array, zip(*values))
    assert sig.shape == (1558, len(OFFSETS), 8)
    np.savez_compressed(
        ROOT / "signals.npz",
        pair_id=pair,
        side=side,
        frame=frame,
        token=token,
        signal=sig.astype(np.float32),
        offsets=OFFSETS,
        columns=[
            "axis",
            "alt",
            "speed",
            "tracks",
            "wide_axis",
            "wide_alt",
            "wide_speed",
            "wide_tracks",
        ],
    )


if __name__ == "__main__":
    main()
