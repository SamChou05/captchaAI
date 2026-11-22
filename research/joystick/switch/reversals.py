"""Label-blind spatial reversal readout and per-event features."""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("JOYSTICK_CACHE", "/private/tmp/joystick")) / "switch"
AXES = {
    "left": "strafe",
    "right": "strafe",
    "forward": "depth",
    "backward": "depth",
    "camera_l": "yaw",
    "camera_r": "yaw",
    "camera_up": "pitch",
    "camera_down": "pitch",
}


def detect(offsets, signal, stat=4, threshold_scale=0.1):
    valid = (offsets >= -14) & (offsets <= 14)
    ts = offsets[valid]
    v = signal[valid, stat]
    motion = signal[valid, 2 if stat < 4 else 6]
    norm = max(0.05, float(np.quantile(np.abs(v), 0.75)))
    th = max(0.02, threshold_scale * float(np.median(abs(v))))
    positive = v > th
    negative = v < -th
    pre = float(negative[:7].mean())
    post = float(positive[-7:].mean())
    established = pre > 0.5
    arrived = post > 0.5
    onset = None
    if established and arrived:
        starts = np.flatnonzero(positive[:-2] & positive[1:-1] & positive[2:])
        for i in starts:
            if ts[i] >= -10 and negative[:i].sum() >= 3:
                onset = int(ts[i])
                break
    detected = onset is not None
    # Post-switch distance in the old direction, in image-width % and
    # equivalent frames at typical speed. Include all post-switch intervals.
    wrong = float(np.maximum(-v[ts >= 0], 0).sum())
    early = float(np.maximum(v[ts < 0], 0).sum())
    return {
        "detected": detected,
        "onset": onset,
        "established": established,
        "arrived": arrived,
        "pre_support": pre,
        "post_support": post,
        "pre_level": -float(v[:7].mean()),
        "post_level": float(v[-7:].mean()),
        "overshoot": wrong / norm,
        "overshoot_pct": wrong,
        "anticipation": early / norm,
        "avg_speed": float(motion.mean()),
        "norm": norm,
        "threshold": th,
    }


def load():
    d = dict(np.load(ROOT / "signals.npz"))
    events = {}
    for pid, b, token, side, z in zip(
        d["pair_id"], d["frame"], d["token"], d["side"], d["signal"]
    ):
        key = (str(pid), int(b))
        rec = events.setdefault(
            key,
            {
                "pair_id": str(pid),
                "frame": int(b),
                "token": str(token),
                "axis": AXES[token],
            },
        )
        assert rec["token"] == token and side not in rec
        rec[side] = {}
        for name, col, s in [
            ("primary", 4, 0.1),
            ("narrow", 0, 0.1),
            ("alternate", 5, 0.1),
            ("loose", 4, 0),
            ("strict", 4, 0.2),
        ]:
            rec[side][name] = detect(d["offsets"], z, col, s)
    assert len(events) == 779
    with (ROOT / "events.jsonl").open("w") as f:
        for row in events.values():
            f.write(json.dumps(row, allow_nan=False) + "\n")
    return list(events.values())


def times(row, method="primary"):
    return [row[s][method]["onset"] for s in ("left", "right")]


def both(row, method="primary"):
    return all(t is not None for t in times(row, method))


def separable(row, min_gap=2):
    if not both(row):
        return False
    l, r = times(row)
    return abs(l - r) >= min_gap


def robust(row):
    if not separable(row):
        return False
    a, b = times(row)
    for m in ("narrow", "alternate"):
        if not both(row, m):
            return False
        c, d = times(row, m)
        if (a - b) * (c - d) <= 0:
            return False
    return True


def quantiles(xs):
    return np.quantile(xs, [0.10, 0.25, 0.5, 0.75, 0.9]).tolist() if len(xs) else None


def coverage(rows):
    all_times = [t for r in rows for t in times(r) if t is not None]
    paired = [r for r in rows if both(r)]
    clear = [r for r in rows if separable(r)]
    shifts = [abs(times(r)[1] - times(r)[0]) for r in paired]
    reported = {
        "events": len(rows),
        "pairs": len({r["pair_id"] for r in rows}),
        "sides": 2 * len(rows),
        "sides_detected": len(all_times),
        "onset_quantiles_frames": quantiles(all_times),
        "before": sum(t < 0 for t in all_times),
        "at": sum(t == 0 for t in all_times),
        "both": len(paired),
        "any_pair_both": len({r["pair_id"] for r in paired}),
        "gap_frames": quantiles(shifts),
        "gap_ge_2": len(clear),
        "robust": sum(robust(r) for r in rows),
        "any_pair_robust": len({r["pair_id"] for r in rows if robust(r)}),
        "left_first": sum(times(r)[0] < times(r)[1] for r in paired),
        "right_first": sum(times(r)[0] > times(r)[1] for r in paired),
    }
    for m in ("narrow", "alternate", "loose", "strict"):
        diffs = []
        for r in rows:
            for a, b in zip(times(r), times(r, m)):
                if a is not None and b is not None:
                    diffs.append(abs(b - a))
        check = [r for r in clear if both(r, m)]
        reported[m] = {
            "co_detected_sides": len(diffs),
            "same_order": sum(
                int(np.diff(times(r))[0] * np.diff(times(r, m))[0] > 0) for r in check
            ),
            "checked_pairs": len(check),
            "abs_errors": quantiles(diffs),
            "mae": float(np.mean(diffs)),
        }
    return reported


if __name__ == "__main__":
    rows = load()
    diag = {"all": coverage(rows)}
    for a in sorted(set(AXES.values())):
        diag[a] = coverage([r for r in rows if r["axis"] == a])
    (ROOT / "coverage.json").write_text(json.dumps(diag, indent=2) + "\n")
    a = diag["all"]
    print({k: v for k, v in a.items() if k not in ("loose", "alternate", "strict")})
