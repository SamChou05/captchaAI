"""Dense optical flow with a common temporal lag in both time-flow conditions."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import ROOT, prepare


def motion(field):
    height, width = field.shape[:2]
    y, x = np.mgrid[:height:6, :width:6]
    points = field[::6, ::6, :].reshape(-1, 2)
    xy = np.column_stack([np.ones(x.size), x.ravel() / width, y.ravel() / width])
    # Robust global affine model, fit on a fixed grid with two Huber updates.
    weight = np.ones(len(points))
    for _ in range(3):
        fit = np.linalg.solve(
            xy.T @ (weight[:, None] * xy), xy.T @ (weight[:, None] * points)
        )
        pred = xy @ fit
        resid = np.linalg.norm(points - pred, axis=1)
        scale = max(0.25, 1.4826 * np.median(resid))
        weight = np.minimum(1.0, scale / np.maximum(resid, 1e-7))
    speed = np.linalg.norm(points, axis=1)
    factor = 10 / width
    return [
        speed.mean() * factor,
        np.quantile(speed, 0.90) * factor,
        (speed > 1.0).mean(),
        np.linalg.norm(pred, axis=1).mean() * factor,
        resid.mean() * factor,
        np.quantile(resid, 0.9) * factor,
    ]


def summarize(values):
    a = np.array(values)
    names = [
        "speed_mean",
        "speed_p90",
        "moving_fraction",
        "affine_speed",
        "residual_speed",
        "residual_p90",
        "pixel_change",
    ]
    result = dict(zip(names, a.mean(0).tolist(), strict=True))
    result.update(speed_sd=float(a[:, 0].std()), speed_peak=float(a[:, 0].max()))
    return result


def one(row):
    path = prepare.MEDIA / row["path"]
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 150 and cap.get(cv2.CAP_PROP_FPS) == 30
    est = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    previous = None
    measurements = []
    try:
        for t in range(150):
            if not cap.grab():
                raise ValueError(f"Could not read frame {t} of {path}")
            if t % 3:
                continue
            ok, bgr = cap.retrieve()
            assert ok
            frame = cv2.cvtColor(
                cv2.resize(bgr, (256, 144), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            if previous is not None:
                field = est.calc(previous, frame, None)
                measurements.append(
                    motion(field) + [cv2.absdiff(frame, previous).mean() / 255]
                )
            previous = frame
    finally:
        cap.release()
    out = {}
    for name, vals in [("full", measurements), ("short", measurements[:9])]:
        out.update({name + "_" + k: x for k, x in summarize(vals).items()})
    return row["id"], out


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as ex:
        scores = dict(ex.map(one, prepare.manifest()))
    prepare.atomic(
        ROOT / "flow.json", json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )
    print(len(scores))


if __name__ == "__main__":
    main()
