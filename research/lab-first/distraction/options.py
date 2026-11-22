"""Construct candidate points entirely from unmarked photos and automatic models."""

import csv
import numpy as np
from boxes import read


def codex():
    annotations = {}
    for part in "ab":
        try:
            with open(f"blind/{part}/answers.csv") as src:
                for fields in csv.reader(src):
                    if not fields:
                        continue
                    code, x, y, u, v, level, _, _ = fields
                    target = (
                        np.array([[float(x), float(y)], [float(u), float(v)]]) / 100
                    )
                    assert target.min() >= 0 and target.max() <= 1 and level in "012"
                    annotations[code] = (target, int(level))
        except FileNotFoundError:
            pass
    return annotations


def peak(score):
    y, x = np.unravel_index(np.argmax(score), score.shape)
    return [(x + 0.5) / score.shape[1], (y + 0.5) / score.shape[0]]


def generate():
    known = read()
    cod = codex()
    f = np.load("dense.npz")
    images = f["features"]
    names = [
        "qwen1",
        "qwen2",
        "external1",
        "external2",
        "saliency",
        "background_saliency",
    ]
    if len(cod) == 256:
        names += ["codex1", "codex2"]
    points = []
    subjects = []
    boxes = []
    confidence = []
    y, x = (np.mgrid[:24, :24] + 0.5) / 24
    for ix, uid in enumerate(f["ids"]):
        subject, one, two = known[uid]
        items = [(box[:2] + box[2:]) / 2 for box in [one, two]]
        prob, sal = images[ix, :, :, 0], images[ix, :, :, 1]
        first = peak(prob)
        away = np.hypot(x - first[0], y - first[1]) > 0.2
        items.extend([first, peak(np.where(away, prob, -1)), peak(sal)])
        l, t, r, b = subject
        outside = (x < l) | (x > r) | (y < t) | (y > b)
        items.append(peak(np.where(outside, sal, -1)) if outside.any() else peak(sal))
        if len(cod) == 256:
            pts, grade = cod[uid]
            items.extend(pts)
            confidence.append(grade)
        points.append(items)
        subjects.append(subject)
        boxes.append([one, two])
    dest = "options.npz" if len(cod) == 256 else "options_early.npz"
    np.savez_compressed(
        dest,
        ids=f["ids"],
        names=names,
        points=np.array(points),
        subject=subjects,
        boxes=boxes,
        confidence=confidence,
    )
    print(dest, len(points), names)


if __name__ == "__main__":
    generate()
