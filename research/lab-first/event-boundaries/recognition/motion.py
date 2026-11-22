"""Cheap visual activity and detail for every one-second candidate window."""

import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image


def activity(path, indices):
    wanted = set(indices.flatten())
    values = {}
    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        stream.thread_count = 1
        for i, frame in enumerate(reader.decode(stream)):
            if i in wanted:
                img = (
                    frame.to_image()
                    .convert("L")
                    .resize((48, 48), Image.Resampling.BILINEAR)
                )
                values[i] = np.asarray(img, dtype=np.float32) / 255.0
    out = []
    for window in indices:
        px = np.stack([values[i] for i in window])
        motion = np.abs(np.diff(px, axis=0)).mean(axis=(1, 2))
        detail = np.abs(np.diff(px, axis=2)).mean()
        out.append([motion.mean(), motion.max(), motion.std(), detail, px.std()])
    return out


if __name__ == "__main__":
    grid = np.load("models/grid.npz")
    root = Path(sys.argv[1])
    rows = [
        (v, i)
        for v, i, t in zip(grid["ids"], grid["indices"], grid["duration"], strict=True)
        if t >= 4 and (root / (v + ".mp4")).is_file()
    ]
    out = [activity(root / (v + ".mp4"), i[:9]) for v, i in rows]
    np.savez_compressed("motion.npz", ids=[v for v, _ in rows], features=np.array(out))
