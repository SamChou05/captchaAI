"""Compute independent reference and no-reference motion measures for each clip."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=4)
def load(k):
    a = np.load(f"frames/{k}.npy")
    # Downsample the entire 49-frame sequence by local color averaging.
    pixel = (
        a.reshape(len(a), 64, 4, 64, 4, 3).mean(axis=(2, 4), dtype="float32") / 255.0
    )
    motion = pixel - pixel[:1]
    steps = np.diff(pixel, axis=0)
    mask = abs(steps).max(axis=-1) > 0.04
    states = np.load(f"latent/{k}.npz")
    return (
        pixel,
        motion,
        steps,
        mask,
        float(states["score"]),
        states["features"].astype("float32"),
    )


def cosine(lhs, rhs):
    return float((lhs * rhs).sum()) / max(
        1e-12, np.linalg.norm(lhs.ravel()) * np.linalg.norm(rhs.ravel())
    )


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def describe(k, ref):
    a, m, d, z, s, h = load(k)
    b, r, e, q, _, g = load(ref)
    n = np.mean(abs(d))
    norm = np.mean(abs(m))
    seq = np.load(f"windows/{k}.npy")
    return {
        "wmreward": np.mean(seq),
        "wm_min": np.min(seq),
        "wm_sparse": s,
        "movement": norm,
        "speed": n,
        "changed": z.mean(),
        "spread": z.any(axis=0).mean(),
        "jitter": np.abs(np.diff(d, axis=0)).mean() / max(1e-8, n),
        "ref_rgb": -np.mean(abs(a - b)),
        "ref_motion": -np.mean(abs(m - r)),
        "ref_norm": -abs(np.mean(abs(r)) - norm),
        "ref_cos": cosine(m, r),
        "ref_spatial_iou": iou(z.any(0), q.any(0)),
        "ref_temporal_iou": iou(z, q),
        "ref_latent": cosine(h, g),
        "ref_latent_motion": cosine(h - h[:1], g - g[:1]),
    }


def read_codes(path, order):
    labels = Path(path).read_text().splitlines()
    assert len(labels) == len(order)
    assert all(len(v) == 3 and v.isdigit() for v in labels)
    return [dict(zip(r["order"], map(int, v))) for v, r in zip(labels, order)]


def run():
    panel = json.loads(Path("panel.json").read_text())
    reader = read_codes("blind/codex.txt", panel)
    second = read_codes("blind/second.txt", panel)
    peak = {int(k): v for k, v in json.loads(Path("peak.json").read_text()).items()}
    kling = {
        int(x["id"]): x["score"]
        for x in map(json.loads, Path("kling.jsonl").read_text().splitlines())
    }
    for i, item in enumerate(panel):
        values = {}
        for k in ("a", "b"):
            key = item[k]
            v = describe(key, item["ref"])
            v["codex_a"] = reader[i][key]
            v["codex_b"] = second[i][key]
            v["codex_mean"] = (v["codex_a"] + v["codex_b"]) / 2
            v["peak"] = peak[key]
            v["kling_visual"], v["kling_motion"], v["kling_text"] = kling[key]
            values[k] = v
        delta = {h: float(values["a"][h] - values["b"][h]) for h in values["a"]}
        item["features"] = delta
        avg = {k: (reader[i][k] + second[i][k]) / 2 for k in item["order"]}
        item["anchor_peak"] = [
            float(np.sign(peak[item[side]] - peak[item["anchor"]]))
            for side in ("a", "b")
        ]
        item["anchor_kling"] = [
            float(np.sign(kling[item[side]][1] - kling[item["anchor"]][1]))
            for side in ("a", "b")
        ]
        item["anchor_codex"] = [
            float(np.sign(avg[item[side]] - avg[item["anchor"]])) for side in ("a", "b")
        ]
    Path("records.json").write_text(json.dumps(panel, separators=(",", ":")))


if __name__ == "__main__":
    run()
