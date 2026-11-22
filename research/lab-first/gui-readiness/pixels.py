"""Offline frame matching and a prefix-only stability rule on the dashboard videos."""

import json
from pathlib import Path

import cv2
import numpy as np

from observe import END


def suffix(mask):
    return int(np.flatnonzero(np.logical_and.accumulate(mask[::-1])[::-1])[0])


def estimate(video):
    cap = cv2.VideoCapture(f"video{video}.mp4")
    assert cap.get(cv2.CAP_PROP_FPS) == 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, END)
    ok, terminal = cap.read()
    assert ok
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    distances = []
    substantial = []
    # Prefix-only: arm once content changes by at least 10% of full intensity
    # on average versus the initial frame, then wait for 400 ms of stability.
    armed = False
    stable_stop = None
    window = []
    history = []
    relative_stops = {24: None, 30: None, 36: None}
    for index in range(END + 1):
        ok, frame = cap.read()
        assert ok
        delta = cv2.absdiff(frame, terminal)
        distances.append(np.mean(cv2.mean(delta)[:3]))
        substantial.append(
            1
            - cv2.countNonZero(cv2.inRange(delta, (0, 0, 0), (15, 15, 15)))
            / delta.shape[0]
            / delta.shape[1]
        )
        small = cv2.resize(frame, (384, 192), interpolation=cv2.INTER_AREA)
        if index == 0:
            initial = small
        armed |= cv2.absdiff(initial, small).mean() > 25.5
        # A post-hoc sensitivity check on a 10 Hz grid, using only past
        # frames. Approximate the match95 terminal rule with the current view.
        if index % 3 == 0:
            history.append(small)
            if armed:
                allowed = 0.05 * cv2.absdiff(initial, small).mean()
                for ticks, stop in relative_stops.items():
                    if stop is not None or index < ticks:
                        continue
                    past = history[-(ticks // 3 + 1) : -1]
                    if all(cv2.absdiff(old, small).mean() <= allowed for old in past):
                        relative_stops[ticks] = index
        if armed and stable_stop is None:
            window.append(small)
            if len(window) == 13:
                if max(cv2.absdiff(old, small).mean() for old in window) <= 0.5:
                    stable_stop = index
                window.pop(0)
    cap.release()
    distances = np.asarray(distances)
    assert distances[-1] == 0
    return {
        "exact": suffix(distances == 0),
        "match95": suffix(distances <= 0.05 * distances[0]),
        "match99": suffix(distances <= 0.01 * distances[0]),
        "area999": suffix(np.array(substantial) < 0.001),
        "stable400": stable_stop,
        **{
            f"relative{round(ticks / 30 * 1000)}": frame
            for ticks, frame in relative_stops.items()
        },
    }


if __name__ == "__main__":
    out = [estimate(i) for i in range(1, 7)]
    Path("pixels.json").write_text(json.dumps(out, indent=2) + "\n")
