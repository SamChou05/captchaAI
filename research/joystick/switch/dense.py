"""Cross-check visible timings using dense Farneback flow, independent of LK tracks."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from measure import ROOT, cv2, decode, events
from reversals import detect, robust, separable, times


def signal(a, b, token):
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    h, w = a.shape
    ys, xs = np.mgrid[5 : h - 5 : 3, 5 : w - 5 : 3]
    uv = flow[ys, xs] * 100 / (3 * w)
    if token in ["forward", "backward"]:
        x = (xs - w * 0.5) * 2 / w
        y = (ys - h * 0.5) * 2 / w
        radial = (uv[..., 0] * x + uv[..., 1] * y) / np.maximum(0.1, np.hypot(x, y))
        return np.median(radial) * (1 if token == "forward" else -1)
    j = int(token in ("camera_up", "camera_down"))
    return np.median(uv[..., j]) * (
        1 if token in ("left", "camera_l", "camera_up") else -1
    )


def measure_clip(args):
    pair, side, path, ev = args
    cv2.setNumThreads(1)
    frames = [
        cv2.resize(
            a, (112, round(a.shape[0] * 112 / 192)), interpolation=cv2.INTER_AREA
        )
        for a in decode(path)
    ]
    rows = []
    offsets = np.arange(-14, 15)
    for b, tok in ev:
        v = np.array([signal(frames[t - 2], frames[t + 1], tok) for t in b + offsets])
        value = detect(offsets, np.column_stack([v, v, abs(v)]), stat=0)["onset"]
        rows.append([pair, side, b, value])
    return rows


def run():
    root = ROOT.parent / "worldreward"
    jobs = []
    for i in map(json.loads, (root / "manifest.jsonl").read_text().splitlines()):
        where = events(i)
        if where:
            jobs.extend(
                [(i["pair_id"], s, root / i[s], where) for s in ["left", "right"]]
            )
    with ProcessPoolExecutor(6) as pool:
        resp = [r for v in pool.map(measure_clip, jobs) for r in v]
    mapping = {(i, s, b): v for i, s, b, v in resp}
    source = list(map(json.loads, (ROOT / "events.jsonl").read_text().splitlines()))
    summary = {}
    for key, idx in [("two_frame", separable), ("lk_robust", robust)]:
        n = paired = concord = 0
        errors = []
        for d in source:
            if not idx(d):
                continue
            n += 1
            indices = [mapping[d["pair_id"], s, d["frame"]] for s in ["left", "right"]]
            if None in indices:
                continue
            paired += 1
            a, b = times(d)
            c, e = indices
            concord += int((a - b) * (c - e) > 0)
            errors.extend([abs(a - c), abs(b - e)])
        summary[key] = {
            "n": n,
            "paired": paired,
            "agree": concord,
            "mean_abs_frames": float(np.mean(errors)),
        }
    (ROOT / "dense.json").write_text(
        json.dumps({"summary": summary, "records": resp}) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    run()
