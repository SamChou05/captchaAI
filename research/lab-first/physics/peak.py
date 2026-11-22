"""Motion overlap during the second in which the reference moves most."""

import json
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def read(url):
    src = Path("videos") / f"{url}.mp4"
    cap = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert n / fps >= 5
    idx = np.floor((np.arange(40) + 0.5) * fps / 8).astype(int)
    data = []
    for i in range(idx[-1] + 1):
        assert cap.grab()
        if i != idx[len(data)]:
            continue
        ok, img = cap.retrieve()
        assert ok
        img = cv2.cvtColor(
            cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        data.append(cv2.GaussianBlur(img, (3, 3), 0).astype(float))
    cap.release()
    frames = np.stack(data).reshape(5, 8, 90, 160)
    # Independent temporal differences within each second, never mixing frames across boundaries.
    return np.maximum(abs(np.diff(frames, axis=1)) - 3, 0).sum(1)


def weighted(a, b):
    x = np.minimum(a, b).sum()
    y = np.maximum(a, b).sum()
    return x / y if y else 1


out = {}
for item in json.loads(Path("panel.json").read_text()):
    reference = read(item["ref"])
    peak = np.argmax(reference.sum(axis=(1, 2)))
    for key in item["order"]:
        if key not in out:
            m = read(key)
            out[key] = weighted(m[peak], reference[peak])
Path("peak.json").write_text(json.dumps(out))
