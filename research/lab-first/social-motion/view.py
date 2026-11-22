"""Decode uniformly spaced original frames up to the reconstructed trim point."""

import cv2
import numpy as np


def frames(uid, end, n, size):
    cap = cv2.VideoCapture(
        "media/" + uid + ".mp4", cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
    )
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert end <= int(cap.get(7))
    ids = np.rint(np.linspace(0, end - 1, n)).astype(int)
    frames = []
    try:
        for i in range(end):
            assert cap.grab()
            if i != ids[len(frames)]:
                continue
            ok, bgr = cap.retrieve()
            assert ok
            frames.append(
                cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)[:, :, ::-1]
            )
    finally:
        cap.release()
    assert len(frames) == n
    return np.stack(frames), {
        "frames_indices": ids.tolist(),
        "fps": fps,
        "total_num_frames": end,
    }
