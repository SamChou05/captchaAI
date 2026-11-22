"""Check onset extraction against synthetic logged changes with precise first reverse frames."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from measure import OPP, ROOT, cv2, signal
from reversals import detect

DIR = ROOT.parent / "controls"
MAP = {
    "turn_right": "camera_r",
    "turn_left": "camera_l",
    "tilt_up": "camera_up",
    "tilt_down": "camera_down",
}


def order(first, dwell=0):
    if first is None:
        return list(range(32))
    seq = [
        25 - max(first - 1 - dwell - t, 0) - max(t - first + 1, 0) for t in range(32)
    ]
    assert min(seq) >= 0 and max(seq) < 32
    assert np.where(np.diff(seq) < 0)[0][0] + 1 == first
    return seq


def read(row):
    cap = cv2.VideoCapture(
        str(DIR / row["path"]), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
    )
    frames = []
    while True:
        good, img = cap.read()
        if not good:
            break
        img = cv2.resize(img, (192, 108), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert len(frames) == 32
    return frames


def check(row):
    cv2.setNumThreads(1)
    frames = read(row)
    token = MAP.get(row["action"], row["action"])
    all = []
    for first, dwell in [(12, 0), (16, 0), (20, 0), (16, 3), (None, 0)]:
        img = [frames[i] for i in order(first, dwell)]
        intervals = np.arange(-14, 15)
        v = np.array(
            [signal(img[i - 2], img[i + 1], 3, OPP[token]) for i in intervals + 16]
        )
        onset = detect(intervals, v, stat=0)["onset"]
        all.append(
            {
                "id": row["id"],
                "true": first,
                "dwell": dwell,
                "guess": onset + 16 if onset is not None else None,
            }
        )
    return all


def run():
    raw = json.loads((DIR / "manifest.json").read_text())
    with ProcessPoolExecutor(5) as pool:
        rows = [r for seq in pool.map(check, raw) for r in seq]
    summary = {}
    for kind in ("instant", "dwell", "none"):
        rs = [
            r
            for r in rows
            if ("none" if r["true"] is None else "dwell" if r["dwell"] else "instant")
            == kind
        ]
        found = [r for r in rs if r["guess"] is not None]
        summary[kind] = {"n": len(rs), "found": len(found)}
        if found and kind != "none":
            d = np.array([r["guess"] - r["true"] for r in found])
            summary[kind].update(
                mae_frames=float(abs(d).mean()),
                bias_frames=float(d.mean()),
                exact=int((d == 0).sum()),
            )
    (ROOT / "synthetic.json").write_text(
        json.dumps({"summary": summary, "observations": rows}, indent=2) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    run()
