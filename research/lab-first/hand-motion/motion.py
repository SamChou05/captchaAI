"""Extract dense flow summaries for each frame pair, without event labels."""

import csv
import itertools

import cv2
import numpy as np

from download import read_frames


def features(frames):
    gray = [cv2.cvtColor(cv2.resize(f, (128, 96)), cv2.COLOR_BGR2GRAY) for f in frames]
    flows = []
    vectors = []
    for first, second in itertools.pairwise(gray):
        flow = cv2.calcOpticalFlowFarneback(
            first, second, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        # Median subtraction suppresses handheld camera translation.
        flow -= np.median(flow, axis=(0, 1))
        speed = np.linalg.norm(flow, axis=2)
        moving = flow[speed >= np.percentile(speed, 80)]
        mean = moving.mean(0)
        coherence = np.linalg.norm(mean) / (
            np.linalg.norm(moving, axis=1).mean() + 1e-6
        )
        discontinuity = np.mean(np.linalg.norm(np.diff(flow, axis=1), axis=2))
        diff = np.abs(second.astype(float) - first)
        vectors.append(
            [
                speed.mean(),
                np.percentile(speed, 95),
                np.mean(speed > 1),
                coherence,
                discontinuity,
                diff.mean(),
            ]
        )
        flows.append(flow)
    # The strongest change in object motion is a zero-shot timing baseline.
    change = [
        np.mean(np.linalg.norm(after - before, axis=2))
        for before, after in itertools.pairwise(flows)
    ]
    return np.array(vectors), np.array(change)


def main():
    cv2.setNumThreads(1)
    ids = []
    flows = []
    peaks = []
    with open("manifest.csv") as f:
        for r in csv.DictReader(f):
            start = int(r["start"])
            frames = read_frames(r["video"])[start : start + 10]
            vec, change = features(frames)
            ids.append(r["key"])
            flows.append(vec)
            peaks.append(change)
    np.savez_compressed(
        "flow.npz", keys=ids, flow=np.stack(flows), change=np.stack(peaks)
    )


if __name__ == "__main__":
    main()
