"""Fixed-budget uniform temporal subsampling of each complete clip."""

import math
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)


def read(asset, n_frames, size):
    path = Path("media") / (asset + ".mp4")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    frames = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        assert total >= n_frames and math.isfinite(fps) and fps > 0, (asset, total, fps)
        indices = np.rint(np.linspace(0, total - 1, n_frames)).astype(int).tolist()
        for i in range(total):
            if not cap.grab():
                raise ValueError((asset, i, total))
            if i == indices[len(frames)]:
                valid, frame = cap.retrieve()
                assert valid
                img = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return np.stack(frames), {
            "frames_indices": indices,
            "fps": fps,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frame_count": total,
        }
    finally:
        cap.release()
