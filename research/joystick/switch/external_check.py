"""Compare reversals localized from pixels alone against human sub-shot boundaries."""

import hashlib
import json
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from measure import ROOT, bases, cv2, fit, flow
from reversals import detect

SOURCE = "https://zenodo.org/api/records/1296098/files/subshot-eval-dataset.zip/content"
CHECKSUM = "45c19f2dcbfafb13ed1156eedfdbc3e0"


def vectors(movie):
    cap = cv2.VideoCapture(str(movie), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    n = 0
    while cap.grab():
        if n % 2 == 0:
            ok, im = cap.retrieve()
            assert ok
            h, w = im.shape[:2]
            frames.append(
                cv2.cvtColor(
                    cv2.resize(
                        im, (192, round(192 * h / w)), interpolation=cv2.INTER_AREA
                    ),
                    cv2.COLOR_BGR2GRAY,
                )
            )
        n += 1
    cap.release()
    vel = np.zeros((len(frames), 3))
    for i in range(2, len(frames) - 1):
        pts, uv, _ = flow(frames[i - 2], frames[i + 1], 3)
        if len(pts) < 6:
            continue
        base, _ = bases(pts)
        co, _, _ = fit(base[:, :, :6], uv)
        vel[i] = [*np.median(uv, axis=0), 0.275 * (co[1] + co[5])]
    return fps, n, vel


def predicted(vel):
    times = []
    last = -100
    offsets = np.arange(-14, 15)
    for i in range(16, len(vel) - 15):
        if i - last < 7:
            continue
        v = vel[i + offsets]
        u = np.median(v[:7], axis=0)
        w = np.median(v[-7:], axis=0)
        k = abs(u).argmax()
        if k != abs(w).argmax() or u[k] * w[k] >= 0:
            continue
        if min(abs(u[k]), abs(w[k])) < 0.05:
            continue
        aligned = v[:, k] * np.sign(w[k])
        src = np.column_stack([aligned, aligned, abs(aligned)])
        result = detect(offsets, src, stat=0)
        if result["onset"] == 0:
            times.append((2 * i, int(k)))
            last = i
    return times


def run():
    cv2.setNumThreads(1)
    archive = ROOT / "external/archive.zip"
    if not archive.exists():
        archive.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(SOURCE, timeout=90) as f:
            archive.write_bytes(f.read())
    assert hashlib.md5(archive.read_bytes()).hexdigest() == CHECKSUM
    z = zipfile.ZipFile(archive)
    clips = [p for p in z.namelist() if "own_videos/own_" in p]
    assert len(clips) == 15
    results = []
    nulls = []
    errors = []
    counts = []
    rng = np.random.default_rng(187)
    for p in clips:
        id = Path(p).stem
        with tempfile.TemporaryDirectory(dir=ROOT / "external") as sub:
            path = Path(sub) / Path(p).name
            path.write_bytes(z.read(p))
            fps, n, vs = vectors(path)
        events = predicted(vs)
        # Labels are read only after all candidate times for this film are frozen.
        labels = np.array(
            [
                int(s)
                for s in z.read("dataset/ground_truth/" + id + ".txt").splitlines()
                if s.strip()
            ]
        )
        labels = labels[(labels > 0) & (labels < n - 1)]
        assert fps > 0 and n > 0
        entry = {
            "id": id,
            "fps": fps,
            "nframes": n,
            "human": labels.tolist(),
            "flow": events,
        }
        if events and not len(labels):
            errors.extend([float("inf")] * len(events))
            nulls.append(np.full((1000, len(events)), np.inf))
            counts.append([len(events), 0])
        if events and len(labels):
            ix = np.array([v for v, _ in events])
            nearest = labels[abs(labels[:, None] - ix).argmin(0)]
            err = (ix - nearest) / fps
            entry["nearest_human"] = nearest.tolist()
            entry["signed_seconds"] = err.tolist()
            count = 1000
            lo, hi = 32, n - 30
            shifted = (ix[None, :] - lo + rng.integers(hi - lo, size=(count, 1))) % (
                hi - lo
            ) + lo
            null = abs(shifted[:, :, None] - labels[None, None, :]).min(axis=2) / fps
            nulls.append(null)
            errors.extend(err.tolist())
            counts.append([len(err), int((abs(err) <= 0.2).sum())])
        results.append(entry)
    abs_err = np.abs(errors)
    null = np.concatenate(nulls, axis=1)
    d = {
        "videos": len(results),
        "with_detection": len(counts),
        "annotated": sum(len(r["human"]) for r in results),
        "detections": len(abs_err),
        "unmatched_no_annotations": int(np.isinf(abs_err).sum()),
        "mean_abs_if_annotated": float(abs_err[np.isfinite(abs_err)].mean()),
        "median_abs_s": float(np.median(abs_err)),
        "median_signed_if_annotated": float(
            np.median(np.asarray(errors)[np.isfinite(errors)])
        ),
        "null_median_s": float(np.median(null)),
        "within_200ms": int((abs_err <= 0.2).sum()),
        "random_shift_200ms": float((null <= 0.2).mean()),
        "within_400ms": int((abs_err <= 0.4).sum()),
        "random_shift_400ms": float((null <= 0.4).mean()),
        "by_video": results,
    }
    (ROOT / "external/results.json").write_text(json.dumps(d, indent=2) + "\n")
    print({k: v for k, v in d.items() if k != "by_video"})


if __name__ == "__main__":
    run()
