"""Construct distinct candidate regions and common eligibility masks for personalized removal."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parent.parent
D = 96
CC = np.ones((3, 3))
Y, X = np.mgrid[:D, :D]


def index(p):
    return np.clip(np.floor(np.asarray(p) * D), 0, D - 1).astype(int)


def interior(mask):
    if not mask.any():
        return np.array([np.nan, np.nan])
    dist = nd.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.where(dist == dist.max())
    mid = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
    return (np.array([x[mid], y[mid]]) + 0.5) / D


def alternate(mask, seed):
    dt = nd.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    # A random near-center click, preserving the identity of the desired first object.
    plausible = np.argwhere(dt >= dt.max() * 0.5)
    y, x = plausible[np.random.default_rng(1951 + int(seed)).integers(len(plausible))]
    return (np.array([x, y]) + 0.5) / D


@dataclass
class Target:
    primary: np.ndarray
    secondary: np.ndarray
    strict: np.ndarray
    next_xy: np.ndarray
    next_mask: np.ndarray
    labels: np.ndarray


def masks(mask, xy, components, segment):
    x, y = index(xy)
    grid, n = nd.label(mask, CC)
    k = grid[y, x]
    assert k > 0
    primary = grid == k
    second = np.zeros_like(primary)
    strict = second.copy()
    largest = second.copy()
    if n > 1 and components > 1:
        dist = nd.distance_transform_edt(~primary)
        for j in range(1, n + 1):
            if j == k:
                continue
            z = grid == j
            area = z.sum()
            sep = dist[z].min()
            if area >= 9 and sep >= 3:
                second |= z
                if area > largest.sum():
                    largest = z
                if area >= 18 and sep >= 8 and (z & segment).sum() <= 0.2 * area:
                    strict |= z
    return Target(primary, second, strict, interior(largest), largest, grid)


def allow(xy, mask):
    x, y = index(xy)
    far = (X - x) ** 2 + (Y - y) ** 2 > 4**2
    if mask.any():
        far &= nd.distance_transform_edt(~mask) > 2
    return far


def asset_rows(which):
    return np.array(
        [r["id"] for r in json.loads(Path(which + ".json").read_text())], int
    )


def candidates(points):
    y, x = np.mgrid[2:D:4, 2:D:4]
    grid = np.column_stack([x.ravel(), y.ravel()])
    return np.vstack([index(points), grid])


def folds(ids):
    def key(name):
        return hashlib.sha256(("photo-review-79" + name).encode()).digest()

    return {p: j % 5 for j, p in enumerate(sorted(ids, key=key))}


class Data:
    def __init__(self, stage=3):
        self.m = dict(np.load(ROOT / "marks.npz"))
        self.opt = dict(np.load(ROOT / "options.npz"))
        self.seg = dict(np.load(ROOT / "segments.npz"))
        f = np.load(ROOT / "dense.npz")
        self.dense = f["features"].astype("float32")
        self.ids = list(self.opt["ids"])
        assert list(f["ids"]) == self.ids == list(self.seg["ids"])
        self.mapping = {k: i for i, k in enumerate(self.ids)}
        self.fold = folds(self.ids)
        self.candidates = np.stack([candidates(v) for v in self.opt["points"]])
        self.xy = np.column_stack([self.m["x"], self.m["y"]])
        p = self.m["panel"]
        known = np.isfinite(self.m["x"])
        self.old = {
            q: np.where((p == 0) & (self.m["id"] == q) & known)[0] for q in self.ids
        }
        self.training = asset_rows("train")
        self.reading = asset_rows("test")
        self.eval = np.where((p == stage) & known)[0]
        self.empty_attempts = int(np.sum((p == stage) & ~known))
        self.stage = stage
        self.target = {}
        self.valid = {}
        self.priv = {}
        all_ix = np.unique(
            np.r_[self.training, self.eval, np.where((p == 0) & known)[0]]
        )
        for i in all_ix:
            seg = self.seg["user"][i]
            target = masks(self.m["mask"][i], self.xy[i], self.m["components"][i], seg)
            self.target[i] = target
            if p[i] != 0:
                self.valid[i] = allow(self.xy[i], seg)
                self.priv[i] = allow(self.xy[i], target.primary)
        for pilot in [self.training, self.eval]:
            workers = set(self.m["worker"][pilot])
            originals = set(self.m["worker"][p == 0])
            assert not workers.intersection(originals)
        assert not set(self.m["worker"][self.training]).intersection(
            self.m["worker"][self.eval]
        )

    def photo(self, i):
        return self.mapping[self.m["id"][i]]

    def columns(self, i):
        x, y = self.candidates[self.photo(i)].T
        return y, x

    def alt(self, i, kind):
        j = self.photo(i)
        if kind == "codex":
            return self.opt["points"][j, 6], self.seg["auto"][j, 6]
        if kind == "other":
            inds = self.old[self.ids[j]]
            k = inds[np.random.default_rng(23114 + int(i)).integers(len(inds))]
            return self.xy[k], self.seg["user"][k]
        if kind == "synthetic":
            return alternate(self.target[i].primary, i), self.seg["user"][i]
        if kind == "true":
            return self.xy[i], self.seg["user"][i]
        raise ValueError(kind)
