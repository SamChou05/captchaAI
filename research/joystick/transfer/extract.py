"""Extract the existing WorldReward flow features from 945 Rapidata clips at 15fps."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from flow.extract import ALIGN, RAW, WIDTH, slot

from .data import MAP

N = 9


def process(clip):
    cv2.setNumThreads(1)
    token = MAP.get(clip["action"], clip["action"])
    path = clip["path"]
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    fps = cap.get(cv2.CAP_PROP_FPS)
    nframes = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    # Nearest native frame to a uniform sample at t/15 seconds, rounding ties upward.
    indices = np.floor(np.arange(N * 8) * fps / 15 + 0.5).astype(int)
    sampled = {indices[t] for t in range(N * 8) if t % 8 in (0, 3, 7)}
    frames = {}
    try:
        assert fps > 0 and nframes > max(sampled), (path, fps, nframes)
        for i in range(max(sampled) + 1):
            if not cap.grab():
                raise ValueError((path, i))
            if i not in sampled:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError((path, i))
            h, w = im.shape[:2]
            reduced = cv2.resize(
                im, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA
            )
            frames[i] = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    results = []
    for t in range(N):
        block = {s: frames[indices[t * 8 + s]] for s in (0, 3, 7)}
        features, align = slot(block, token)
        results.append(features + align)
    return np.round(results, 6), fps, nframes


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "ranking", type=Path, help="Folder containing clips.json and pairs.json"
    )
    cli.add_argument("output", type=Path, help="Output .npz with extracted features")
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads((args.ranking / "clips.json").read_text())
    attrs = []
    fps = []
    frames = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i, (r, f, n) in enumerate(pool.map(process, rows), 1):
            attrs.append(r)
            fps.append(f)
            frames.append(n)
            if i % 100 == 0:
                print(i, flush=True)
    assert np.isfinite(attrs).all()
    np.savez_compressed(
        args.output,
        ids=[r["id"] for r in rows],
        names=RAW + ALIGN,
        features=np.array(attrs, dtype=np.float32),
        fps=fps,
        frames=frames,
    )
