"""Reproduce the recorded-reference controls with the original 49-frame sampling."""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend import cosine, extract, frame_tensor, setup, window
from motion import measure

RECORDED = Path(__file__).resolve().parents[1]
DEFAULT_MEDIA = Path("/private/tmp/lab-first/physics-real")
ADJACENT = Path("/private/tmp/lab-first/physics")
WEIGHTS_SHA = "ad0d49df6565ffeb7f837023ee149e27362d24c06332fa4a504e169d86b16eb0"


def checksum(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def associations():
    items = {}
    for r, a, b in json.loads((RECORDED / "extended/cases.json").read_text()):
        for k in (str(a), str(b)):
            assert items.setdefault(k, str(r)) == str(r)
    refs = sorted(set(items.values()), key=int)
    assert len(items) == 185 and len(refs) == 37 and not set(items).intersection(refs)
    items.update({k: k for k in refs})
    return items


def prepare(items, video, reuse):
    hashes = {}
    for path in (RECORDED / "hashes.json", RECORDED / "extended/hashes.json"):
        hashes.update(json.loads(path.read_text()))
    folders = {"frames": ".npy", "latent": ".npz", "windows": ".npy"}
    for path in folders:
        Path(path).mkdir(exist_ok=True)
    missing = []
    for uid, ref in items.items():
        src = video(uid, ref)
        assert checksum(src) == hashes[uid], src
        if reuse and (reuse / "videos" / src.name).is_file():
            assert checksum(reuse / "videos" / src.name) == hashes[uid]
            for folder, ext in folders.items():
                target = Path(folder) / (uid + ext)
                origin = reuse / target
                if origin.is_file():
                    if target.exists():
                        assert target.read_bytes() == origin.read_bytes()
                    else:
                        target.symlink_to(origin)
        if not Path("frames", uid + ".npy").exists():
            missing.append(src)
    with ThreadPoolExecutor(3) as threads:
        list(threads.map(extract, missing))


def infer(items, checkpoint):
    assert checksum(checkpoint / "model.safetensors") == WEIGHTS_SHA
    model = None
    for uid in items:
        pooled = Path("latent", uid + ".npz")
        seq = Path("windows", uid + ".npy")
        if pooled.exists() and seq.exists():
            continue
        if model is None:
            device, model = setup(str(checkpoint))
        data = np.load(Path("frames", uid + ".npy"))
        assert data.shape == (49, 256, 256, 3) and data.dtype == np.uint8
        if not pooled.exists():
            sample = data[np.linspace(0, 48, 16, dtype=int)]
            score, features = window(model, frame_tensor(sample, device))
            tmp = pooled.with_suffix(".tmp.npz")
            np.savez(tmp, score=score, features=features)
            tmp.replace(pooled)
        if not seq.exists():
            similarity = []
            for start in (0, 8, 16, 24, 32):
                score, _ = window(model, frame_tensor(data[start : start + 16], device))
                similarity.append(score)
            tmp = seq.with_suffix(".tmp.npy")
            np.save(tmp, np.array(similarity))
            tmp.replace(seq)


def score(items, motion):
    states = {}
    for uid in items:
        with np.load(Path("latent", uid + ".npz")) as array:
            states[uid] = array["features"].astype(np.float32)
    result = {}
    for uid, ref in items.items():
        a, b = states[uid], states[ref]
        w = np.load(Path("windows", uid + ".npy"))
        assert w.shape == (5,) and a.shape == b.shape == (8, 2, 2, 1280)
        result[uid] = dict(
            wmreward=float(w.mean()),
            latent_reference=float(cosine(a, b)),
            latent_reference_motion=float(cosine(a - a[:1], b - b[:1])),
            **motion[uid],
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", type=Path, default=DEFAULT_MEDIA)
    parser.add_argument("--cache", type=Path, default=DEFAULT_MEDIA / "latent-control")
    parser.add_argument("--checkpoint", type=Path, default=ADJACENT / "jepah")
    parser.add_argument(
        "--reuse", type=Path, help="Adjacent physics cache with identical videos"
    )
    args = parser.parse_args()
    root = args.media.resolve()
    checkpoint = args.checkpoint.resolve()
    reuse = args.reuse.resolve() if args.reuse else None
    args.cache.mkdir(parents=True, exist_ok=True)
    os.chdir(args.cache)

    def video(uid, ref):
        base = root if uid == ref else root / "extended"
        return base / "videos" / (uid + ".mp4")

    items = associations()
    prepare(items, video, reuse)
    infer(items, checkpoint)
    scores = score(items, measure(items, video))
    for name, data in [("references", items), ("scores", scores)]:
        tmp = Path(name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        tmp.replace(name + ".json")


if __name__ == "__main__":
    main()
