"""Align original paint masks, proxy coordinates and image-only controls."""

import hashlib

import numpy as np
from scipy import ndimage

D = 96
PIXELS = D * D


def coordinates(xy):
    # Conversion shared with original mask parser. Empty submits have sentinel -1.
    vals = np.clip(np.nan_to_num(xy) * D, 0, D - 1).astype(int)
    return np.where(np.isfinite(xy).all(-1), vals[..., 0] + D * vals[..., 1], -1)


def panels(path):
    d = dict(np.load(path))
    people = [set(d["worker"][d["panel"] == j]) for j in range(4)]
    assert sum(map(len, people)) == len(set.union(*people))
    loc = coordinates(np.stack([d["x"], d["y"]], axis=1))
    rows = {}
    for key in np.unique(d["id"]):
        batches = []
        for j in range(4):
            selected = (d["id"] == key) & (d["panel"] == j)
            m = d["mask"][selected].reshape(-1, PIXELS)
            pts = loc[selected]
            assert np.array_equal(pts >= 0, m.any(axis=1))
            assert np.all(m[pts >= 0, pts[pts >= 0]])
            batches.append({"mask": m, "point": pts, "worker": d["worker"][selected]})
        rows[key] = batches
    return rows


def folds(ids):
    order = sorted(
        ids, key=lambda x: hashlib.sha256(("photo-review-79" + x).encode()).hexdigest()
    )
    return {ident: k % 5 for k, ident in enumerate(order)}


def admissible(early, k, radius=0):
    key = (early["mask"].sum(0) >= k).reshape(D, D)
    if radius and key.any():
        key = ndimage.distance_transform_edt(~key) <= radius
    return np.r_[key.flatten(), (early["point"] < 0).sum() >= k]


def point_hits(key, points):
    return key[points] & (points >= 0)


def region_key(early):
    mask = admissible(early, 2)[:PIXELS].reshape(D, D)
    return ndimage.label(mask, structure=np.ones((3, 3)))[0].ravel()


def late_points(path):
    with np.load(path) as predictions:
        return dict(zip(predictions["ids"], predictions["points"], strict=True))


def boot(n):
    return np.random.default_rng(778).multinomial(n, np.ones(n) / n, 2000)


def interval(a, b, draw):
    a = np.asarray(a)
    b = np.asarray(b)
    denom = draw @ b
    ok = denom > 0
    if not ok.any():
        return None
    return [a.sum() / b.sum(), *np.percentile((draw @ a)[ok] / denom[ok], [2.5, 97.5])]
