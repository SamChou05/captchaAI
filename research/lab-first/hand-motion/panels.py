"""Render ten chronological frames per row with opaque labels for visual inspection."""

import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from download import read_frames

with open("manifest.csv") as f:
    rows = [r for r in csv.DictReader(f) if r["arm"] == sys.argv[1]]
random.Random(90611).shuffle(rows)
Path("panels").mkdir(exist_ok=True)
with open("panel-key.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["id", "key"])
    for base in range(0, len(rows), 5):
        panel = np.full((5 * 130, 10 * 151, 3), 255, np.uint8)
        for j, r in enumerate(rows[base : base + 5]):
            i = base + j + 1
            w.writerow([i, r["key"]])
            start = int(r["start"])
            frames = read_frames(r["video"])[start : start + 10]
            for k, frame in enumerate(frames):
                h, x = frame.shape[:2]
                scale = min(150 / x, 105 / h)
                small = cv2.resize(frame, (round(scale * x), round(scale * h)))
                y = j * 130 + 23
                panel[y : y + small.shape[0], k * 151 : k * 151 + small.shape[1]] = (
                    small
                )
                label = f"{i} {r['action']}  {k}" if k == 0 else str(k)
                cv2.putText(
                    panel,
                    label,
                    (k * 151 + 2, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
        cv2.imwrite(
            f"panels/{base // 5 + 1}.jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 93]
        )
