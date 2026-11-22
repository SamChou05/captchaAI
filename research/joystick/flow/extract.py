"""Extract label-blind camera-motion features from WorldReward-Bench video pairs."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

WIDTH = 192
RAW = [
    "tracked",
    "retention",
    "fb_error",
    "track_error",
    "coverage_x",
    "coverage_y",
    "dx",
    "dy",
    "dx_sd",
    "dy_sd",
    "speed",
    "speed_p90",
    "coherence",
    "motion_fraction",
    "right_fraction",
    "down_fraction",
    "outward_fraction",
    "affine_dx",
    "affine_dy",
    "expansion",
    "roll",
    "shear_x",
    "shear_y",
    "projective_dx",
    "projective_dy",
    "projective_qx",
    "projective_qy",
    "translation_residual",
    "affine_residual",
    "projective_residual",
    "yaw_residual",
    "yaw_dx",
    "pitch_dy",
    "parallax_x",
    "parallax_y",
    "flow_center_x",
    "flow_edge_x",
    "flow_top_x",
    "flow_bottom_x",
    "flow_center_y",
    "flow_edge_y",
    "flow_top_y",
    "flow_bottom_y",
    "intensity_change",
    "subwindow_dx_delta",
    "subwindow_dy_delta",
]
ALIGN = [
    "field_cosine",
    "field_projection",
    "field_relative_residual",
    "positive_fraction",
    "strafe_projection",
    "advance_projection",
    "yaw_projection",
    "pitch_projection",
]
PATH = Path("/private/tmp/joystick")
LK = {
    "winSize": (19, 19),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.04),
}


def command(token):
    out = np.zeros(4)
    for word in token.split("+"):
        if word.startswith("camera_"):
            v = word.removeprefix("camera_")
            v = {"up": "u", "down": "d"}.get(v, v)
            assert v in ("l", "r", "u", "d", "ul", "ur", "dr", "dl"), token
            out[2] = int("r" in v) - int("l" in v)
            out[3] = int("u" in v) - int("d" in v)
        else:
            parts = word.split("_")
            assert set(parts) <= {"left", "right", "forward", "backward"}, token
            out[0] = int("right" in parts) - int("left" in parts)
            out[1] = int("forward" in parts) - int("backward" in parts)
    return out


def flow(a, b, delta):
    h, w = a.shape
    p = cv2.goodFeaturesToTrack(a, 100, 0.008, 7)
    if p is None or len(p) < 4:
        return np.empty((0, 2)), np.empty((0, 2)), [0, 0, 0, 0]
    q, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **LK)
    back, good, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **LK)
    p, q, back = (c.reshape(-1, 2) for c in (p, q, back))
    fb = np.linalg.norm(back - p, axis=1)
    keep = (
        (ok.ravel() != 0)
        & (good.ravel() != 0)
        & (fb <= 1.5)
        & (q[:, 0] >= 0)
        & (q[:, 0] < w)
        & (q[:, 1] >= 0)
        & (q[:, 1] < h)
    )
    pts = (p[keep] - np.array([(w - 1) / 2, (h - 1) / 2])) / (w / 2)
    uv = (q[keep] - p[keep]) * (100 / (w * delta))
    n = keep.sum()
    quality = [
        n,
        n / len(p),
        float(fb[keep].sum()) / max(n, 1),
        float(err.ravel()[keep].sum()) / max(n, 1),
    ]
    return pts, uv, quality


def bases(pts):
    x, y = pts.T
    one = np.ones_like(x)
    zero = np.zeros_like(x)
    # Flow from camera strafe right, advance, yaw right, pitch up in a static scene.
    vectors = np.stack(
        [
            np.stack([-one, zero], 1),
            pts,
            np.stack([-1 - x * x, -x * y], 1),
            np.stack([x * y, 1 + y * y], 1),
        ],
        -1,
    )
    mat = np.zeros((len(x), 2, 8))
    affine = np.column_stack([one, x, y])
    mat[:, 0, :3] = affine
    mat[:, 1, 3:6] = affine
    mat[:, 0, 6:] = np.column_stack([x * x, x * y])
    mat[:, 1, 6:] = np.column_stack([x * y, y * y])
    return mat, vectors


def fit(mat, uv):
    design = mat.reshape(-1, mat.shape[-1])
    regularizer = 0.0002 * len(uv) * np.eye(design.shape[1])
    v = uv.ravel()
    weight = np.ones(len(v))
    for i in range(2):
        xt = design.T * weight
        beta = np.linalg.solve(xt @ design + regularizer, xt @ v)
        res = (v - design @ beta).reshape(-1, 2)
        if i == 0:
            norm = np.linalg.norm(res, axis=1)
            weight = np.repeat(
                np.minimum(1, (1.5 * np.median(norm) + 0.02) / (norm + 1e-8)), 2
            )
    return beta, float(np.linalg.norm(res, axis=1).mean()), res


def slot(frames, token):
    flows = [flow(frames[i], frames[j], j - i) for i, j in [(0, 3), (3, 7)]]
    pts = np.concatenate([r[0] for r in flows])
    uv = np.concatenate([r[1] for r in flows]).astype(float)
    quality = np.mean([r[2] for r in flows], axis=0)
    if len(uv) < 4:
        return [*quality] + [0.0] * (len(RAW) - 4), [0.0] * len(ALIGN)
    mat, vec = bases(pts)
    a, ares, _ = fit(mat[:, :, :6], uv)
    b, bres, _ = fit(mat, uv)
    omega, rres, par = fit(vec[:, :, 2:], uv)
    mean = uv.mean(0)
    speed = np.linalg.norm(uv, axis=1)
    center = abs(pts[:, 0]) < 0.5
    top = pts[:, 1] < 0
    pools = [uv[m].mean(0) if m.any() else mean for m in (center, ~center, top, ~top)]
    first, last = [v.mean(0) if len(v) else mean for _, v, _ in flows]
    values = [
        *quality,
        *pts.std(0),
        *mean,
        *uv.std(0),
        speed.mean(),
        np.percentile(speed, 90),
        np.linalg.norm(mean) / (speed.mean() + 0.001),
        (speed > 0.1).mean(),
        (uv[:, 0] > 0.01).mean(),
        (uv[:, 1] > 0.01).mean(),
        ((uv * pts).sum(1) > 0.01).mean(),
        a[0],
        a[3],
        (a[1] + a[5]) / 2,
        (a[4] - a[2]) / 2,
        (a[1] - a[5]) / 2,
        (a[2] + a[4]) / 2,
        b[0],
        b[3],
        b[6],
        b[7],
        np.linalg.norm(uv - mean, axis=1).mean(),
        ares,
        bres,
        rres,
        -omega[0],
        omega[1],
        *par.std(0),
        *np.array(pools).T.ravel(),
        cv2.absdiff(frames[0], frames[7]).mean() / 255,
        *(last - first),
    ]
    # Command enters only after the observed features have been computed.
    action = command(token)
    expected = vec @ action
    prod = (expected * uv).sum(1)
    size = (expected**2).sum(1)
    proj = prod.mean() / (size.mean() + 0.0001)
    rms = np.mean(speed**2) ** 0.5
    cosine = prod.mean() / (size.mean() ** 0.5 * rms + 0.0001)
    residual = np.mean(np.sum((uv - max(0, proj) * expected) ** 2, axis=1)) ** 0.5 / (
        rms + 0.001
    )
    projections = (vec * uv[:, :, None]).sum(axis=1).mean(0) / (
        (vec**2).sum(axis=1).mean(0) + 0.0001
    )
    align = [cosine, proj, residual, (prod > 0).mean(), *(projections * action)]
    assert len(values) == len(RAW)
    return values, align


def decode(path, n):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    out = []
    try:
        for i in range(8 * n):
            if not cap.grab():
                raise ValueError(f"{path}: missing frame {i}")
            if i % 8 not in (0, 3, 7):
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise ValueError(f"{path}: cannot decode frame {i}")
            h, w = im.shape[:2]
            reduced = cv2.resize(
                im, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA
            )
            out.append(cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY))
        if cap.grab():
            raise ValueError(f"{path}: extra frames")
    finally:
        cap.release()
    return out


def process(task):
    cv2.setNumThreads(1)
    key, side, path, tokens = task
    frames = decode(path, len(tokens))
    result = []
    for t, token in enumerate(tokens):
        block = dict(zip((0, 3, 7), frames[t * 3 : t * 3 + 3]))
        result.append(slot(block, token))
    feats, align = map(np.array, zip(*result))
    return {
        "pair_id": key,
        "side": side,
        "features": feats.round(6).tolist(),
        "alignment": align.round(6).tolist(),
    }


def aggregate(row):
    arrays = np.column_stack((row["features"], row["alignment"]))
    fields = {}
    for label, stats in [("mean", arrays.mean(0)), ("sd", arrays.std(0))]:
        fields.update(
            {k + "_" + label: round(float(v), 6) for k, v in zip(RAW + ALIGN, stats)}
        )
    return {"pair_id": row["pair_id"], "side": row["side"], "features": fields}


def tasks(root):
    with (root / "manifest.jsonl").open() as file:
        for line in file:
            r = json.loads(line)
            assert (
                r["num_frames"] == 184
                and len(r["actions"]) == 23
                and r["frames_per_action"] == 8
            )
            for side in ("left", "right"):
                yield r["pair_id"], side, root / r[side], r["actions"]


def write(row, f):
    f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    f.flush()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=PATH / "worldreward")
    cli.add_argument("--out", type=Path, default=PATH / "flow")
    cli.add_argument("--workers", type=int, default=7)
    opt = cli.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    schema = {
        "version": 1,
        "slot_features": RAW,
        "alignment_features": ALIGN,
        "command_features": ALIGN,
        "clip_features": [k + "_" + s for s in ("mean", "sd") for k in RAW + ALIGN],
        "units": "Flow is percent of frame width per source frame. x right, y down. Slot s uses frames 8s+[0,3,7].",
        "format": "slots.jsonl: pair_id, side, features[23][slot_features], alignment[23][alignment_features]. features.jsonl: pair_id, side, features{name:value}.",
    }
    jobs = list(tasks(opt.root))
    start = time.monotonic()
    if not jobs or len({(a, b) for a, b, _, _ in jobs}) != len(jobs):
        raise ValueError("Manifest must contain unique, nonempty clip jobs")
    with TemporaryDirectory(dir=opt.out) as tmp:
        stage = Path(tmp)
        (stage / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")
        with (
            (stage / "slots.jsonl").open("w") as slots,
            (stage / "features.jsonl").open("w") as clips,
            ProcessPoolExecutor(opt.workers) as pool,
        ):
            for i, row in enumerate(pool.map(process, jobs), 1):
                write(row, slots)
                write(aggregate(row), clips)
                if i % 100 == 0:
                    print(i, round(time.monotonic() - start, 1), flush=True)
        for name in ("slots.jsonl", "features.jsonl", "schema.json"):
            (stage / name).replace(opt.out / name)
    print("finished", len(jobs), flush=True)


if __name__ == "__main__":
    main()
