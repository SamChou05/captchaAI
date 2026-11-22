"""Three Physics-IQ motion overlap components at a common rate of ten frames per second."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def masks(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    times = np.arange(50) / 10
    at = np.rint(times * cap.get(cv2.CAP_PROP_FPS)).astype(int)
    assert len(set(at)) == 50 and at[-1] < cap.get(cv2.CAP_PROP_FRAME_COUNT)
    kernel = np.ones((5, 5), np.uint8)
    ix = 0
    result = []
    try:
        for j in range(at[-1] + 1):
            assert cap.grab(), (path, j)
            if j != at[ix]:
                continue
            ix += 1
            ok, bgr = cap.retrieve()
            assert ok
            grey = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            if j == 0:
                average = grey.astype("float64")
                result.append(np.zeros((180, 320), bool))
                continue
            cv2.accumulateWeighted(grey, average, 0.3)
            changed = cv2.absdiff(grey, cv2.convertScaleAbs(average)) > 10
            mask = cv2.morphologyEx(
                changed.astype("uint8") * 255, cv2.MORPH_OPEN, kernel
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            result.append(cv2.resize(mask, (320, 180)) > 127)
    finally:
        cap.release()
    return np.stack(result)


def iou(x, y, axis=None):
    intersect = np.minimum(x, y).sum(axis=axis)
    union = np.maximum(x, y).sum(axis=axis)
    return float(
        np.mean(
            np.divide(
                intersect, union, out=np.ones(np.shape(union), float), where=union > 0
            )
        )
    )


def components(x, y):
    spatial = iou(x.any(0), y.any(0))
    weighted = iou(x.sum(0), y.sum(0))
    temporal = iou(x, y, (1, 2))
    return {
        "spatial_iou": spatial,
        "weighted_spatial_iou": weighted,
        "temporal_iou": temporal,
        "physics_iq_motion": (spatial + weighted + temporal) / 3,
    }


def measure(items, original):
    cv2.setNumThreads(1)
    refs = {}
    for uid, ref in items.items():
        refs.setdefault(ref, []).append(uid)

    def compute(entry):
        ref, keys = entry
        rm = masks(original(ref, ref))
        return {
            k: components(rm, rm if k == ref else masks(original(k, ref))) for k in keys
        }

    out = {}
    with ThreadPoolExecutor(3) as pool:
        for partial in pool.map(compute, refs.items()):
            out.update(partial)
    assert set(out) == set(items)
    return out
