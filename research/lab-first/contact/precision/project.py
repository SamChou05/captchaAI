"""Project empirical signed motor offsets into the original image coordinates."""

import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from fetch_taps import ROOT, verify

sys.path.insert(0, str(ROOT.parent))
from compare import inputs, rows
from fetch import manifest


def quantiles(v):
    return dict(
        zip(
            ["q10", "med", "q90"],
            map(float, np.quantile(v, [0.1, 0.5, 0.9])),
            strict=True,
        )
    )


def table(file):
    with verify(file).open() as f:
        return list(csv.DictReader(f))


@dataclass
class Phone:
    screen: np.ndarray
    target: np.ndarray
    offset: np.ndarray
    pid: np.ndarray
    trial: np.ndarray
    valid: np.ndarray
    stats: dict


def devices():
    phones = {}
    data = table("HandSize.csv")
    for device in table("HandSizeDevices.csv"):
        name = device["Phone"]
        size = np.array([float(device["ScreenWidth"]), float(device["ScreenHeight"])])
        unit = 25.4 / np.array([float(device["ScreenDpi" + d]) for d in ("X", "Y")])
        selected = [r for r in data if r["Phone"] == name]

        def col(name, dtype=float, selected=selected):
            return np.array([r[name] for r in selected], dtype=dtype)

        target = np.stack([col("TargetX"), col("TargetY")], axis=1)
        offset = np.stack([col("TouchX"), col("TouchY")], axis=1) - target
        reported = col("ErrorMM")
        np.testing.assert_allclose(
            np.linalg.norm(offset, axis=1) * unit[0], reported, atol=1e-9
        )
        pid = col("PID", int)
        trial = col("Trial", int)
        valid = col("Outlier", str) == "False"
        assert len(set(pid)) == 27
        for u in np.unique(pid):
            assert sorted(trial[pid == u]) == list(range(500))
        radial = np.linalg.norm(offset * unit, axis=1)
        stats = {
            "screen_mm": (size * unit).tolist(),
            "n": len(pid),
            "n_valid": int(valid.sum()),
            "people": len(set(pid)),
            "error_mm": quantiles(radial),
            "mean_valid_error": radial[valid].mean(),
            "time": quantiles(col("SelectionTimeSeconds")),
        }
        phones[name] = Phone(
            size * unit, target * unit, offset * unit, pid, trial, valid, stats
        )
    return phones


STRONG = Path(os.environ.get("CONTACT_STRONG", ROOT.parent / "strong"))


def data():
    d = inputs()
    r = rows(STRONG / "roma.jsonl")
    assert set(d["id"]) == set(r)
    size = []
    for k in d["id"]:
        m = manifest(k)
        size.append([m["width"], m["height"]])
    size = np.array(size)
    d["span"] = size / np.linalg.norm(size, axis=-1, keepdims=True)
    d["roma"] = (
        np.stack([r[k]["points"]["backward"] for k in d["id"]]) * d["span"][:, None, :]
    )
    d["roma_box"] = (
        np.stack([r[k]["points"]["box_similarity"] for k in d["id"]])
        * d["span"][:, None, :]
    )
    d["baseline"] = d["roma"][:, 1]
    d["shift"] = d["object"][:, 1] - d["object"][:, 0]
    d["ideal"] = d["y"][:, 0] + d["shift"]
    return d


def layout(d, key):
    span = d["span"]
    xy = d["box"]
    lo = xy.min(1)
    hi = xy.max(1)
    mid = (lo + hi) / 2
    if key.startswith("track"):
        frac = np.full(len(span), 1 / int(key[5:]))
        mid = d["object"][:, 0]
    else:
        bound = 1 if key == "full" else int(key[3:])
        frac = np.clip(1.5 * ((hi - lo) / span).max(axis=1), 1 / bound, 1)
    size = span * frac[:, None]
    origin = np.clip(mid - size / 2, 0, span - size)
    return origin, size, frac


def physical(d, screen, key):
    origin, size, _ = layout(d, key)
    width = screen[0] - 4
    scale = size[:, 0:1] / width
    loc = (screen - size / scale) / 2 + (d["y"][:, 0] - origin) / scale
    return loc, scale


def neighborhood(phone, loc, k, subset):
    keep = np.ones(len(phone.pid), bool)
    if subset == "filtered":
        keep = phone.valid
    elif subset == "early":
        keep = phone.trial < 50
    taps = []
    dist = []
    indices = []
    for uid in np.unique(phone.pid):
        ix = np.where(keep & (phone.pid == uid))[0]
        assert len(ix) >= k
        ds = cdist(loc, phone.target[ix])
        nearest = np.argsort(ds, axis=1, kind="stable")[:, :k]
        taps.append(phone.offset[ix[nearest]])
        indices.extend(ix[nearest].ravel())
        dist.extend(np.take_along_axis(ds, nearest, axis=1).ravel())
    taps = np.stack(taps, axis=1)
    return taps, {
        "neighbors": k,
        "unique_source_taps": len(set(indices)),
        "distance_mm": quantiles(dist),
        "matched_error_mm": quantiles(np.linalg.norm(taps, axis=-1)),
    }


def tap_samples(d, phones, key, k=20, subset="all", fixed=False):
    origin, size, frac = layout(d, key)
    lo = origin[:, None, None, :]
    hi = (origin + size)[:, None, None, :]
    a = d["y"][:, 0, None, None, :]
    covered = ((a >= lo) & (a <= hi)).all(-1)
    samples = []
    valid = []
    details = {}
    for name, phone in phones.items():
        loc, scale = physical(d, phone.screen, key)
        if fixed:
            loc, _ = physical(d, phone.screen, "full")
        taps, meta = neighborhood(phone, loc, k, subset)
        touch = a + taps * scale[:, None, None, :]
        inside = ((touch >= lo) & (touch <= hi)).all(-1) & covered
        details[name] = {
            **meta,
            "fraction_fallback": 1 - inside.mean(),
            "mm_at_1pct": quantiles(0.01 / scale),
        }
        samples.append(touch)
        valid.append(inside)
    extra = {
        "outside_crop": int((~covered).sum()),
        "zoom": quantiles(1 / frac),
        "phones": details,
        "median_source_crop_width_px": float(np.median(480 * frac)),
    }
    return np.stack(samples, axis=2), np.stack(valid, axis=2), extra


def project(d, phones, key, k=20, subset="all", fixed=False):
    touch, inside, info = tap_samples(d, phones, key, k, subset, fixed)
    proposed = touch + d["shift"][:, None, None, None, :]
    return np.where(
        inside[..., None], proposed, d["baseline"][:, None, None, None, :]
    ), info
