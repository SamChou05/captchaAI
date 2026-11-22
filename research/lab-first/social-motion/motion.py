"""Relationship features from measured movement and a final-frame RGB control."""

import json
from pathlib import Path

import numpy as np

from view import frames


def norm(x):
    return np.linalg.norm(x, axis=-1)


def features(raw):
    x = raw[:, :, :2]
    step = np.diff(x, axis=1)
    speed = norm(step)
    a, b = x[0], x[1]
    dist = norm(a - b)
    s, t = step[0], step[1]
    cosine = np.sum(s * t, axis=1) / (speed[0] * speed[1] + 1e-9)
    out = [
        dist[0],
        dist[-1],
        dist.min(),
        dist.mean(),
        dist.std(),
        len(dist),
        norm((a[-1] - a[0]) - (b[-1] - b[0])),
        (dist < 4).mean(),
        (dist < 6).mean(),
        cosine.mean(),
        (cosine > 0.5).mean(),
        (cosine < -0.5).mean(),
    ]
    out.extend(np.sort(speed[:2].sum(1)))
    out.extend(np.sort(speed[2:].sum(1)))
    for o in x[2:]:
        d1 = norm(o - a)
        d2 = norm(o - b)
        out.extend(
            [
                min(d1.min(), d2.min()),
                max(d1.min(), d2.min()),
                np.maximum(d1, d2).min(),
                min((d1 < 3).mean(), (d2 < 3).mean()),
                ((d1 < 3) & (d2 < 3)).mean(),
                max(d1[-1], d2[-1]),
                np.ptp(o, axis=0).max(),
            ]
        )
    return out


def end_pixels(uid, end):
    # Bright red and green triangles are distinct from the darker goal squares.
    img = frames(uid, end, 2, (480, 360))[0][-1]
    red, green, blue = img.transpose(2, 0, 1)
    a = np.argwhere((red > 200) & (green < 70) & (blue < 70))
    b = np.argwhere((green > 200) & (red < 70) & (blue < 70))
    if not len(a) or not len(b):
        return 1.0
    return float(norm(a.mean(0) - b.mean(0)) / 300.0)


def main():
    tr = dict(np.load("paths.npz"))
    rows = json.loads(Path("items.json").read_text())
    seq = []
    pref = []
    last = []
    for r in rows:
        x = tr[r["id"]]
        seq.append(features(x))
        n = max(2, round(len(x[0]) * min(1, 2.5 / r["duration"])))
        pref.append(features(x[:, :n]))
        last.append(end_pixels(r["id"], r["frames_used"]))
    np.savez_compressed(
        "features.npz",
        trajectory=seq,
        prefix=pref,
        last=last,
        ids=[r["id"] for r in rows],
    )


if __name__ == "__main__":
    main()
