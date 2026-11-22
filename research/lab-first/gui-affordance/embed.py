"""DINOv2 embeddings from pixels, ignoring all behavioral and clickability labels."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
WEIGHTS = CACHE / "dino"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def pixels(img, size):
    img = img.resize(size, Image.Resampling.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255
    return ((arr - MEAN) / STD).transpose(2, 0, 1)


def coords(row):
    wh = np.tile([row["frame_width"], row["frame_height"]], 2)
    return np.clip(row["bounds"] / wh, 0, 1)


def crop(img, xy):
    width, height = img.size
    l, t, r, b = xy * np.array([width, height, width, height])
    # Expand with context and avoid subpixel crops or extreme shape distortion.
    rw, rh = r - l, b - t
    cw = max(1.3 * rw, 0.6 * rh, 0.1 * width)
    ch = max(1.3 * rh, 0.6 * rw, 0.1 * width)
    x, y = (l + r) / 2, (t + b) / 2
    box = (
        max(0, x - cw / 2),
        max(0, y - ch / 2),
        min(width, x + cw / 2),
        min(height, y + ch / 2),
    )
    return pixels(img.crop(box), (196, 196))


def pool(patches, xy):
    l, t, r, b = xy * np.array([16, 28, 16, 28])
    x, y = np.arange(16), np.arange(28)
    wx = np.maximum(0, np.minimum(x + 1, r) - np.maximum(x, l))
    wy = np.maximum(0, np.minimum(y + 1, b) - np.maximum(y, t))
    weights = wy[:, None] * wx
    if weights.sum() == 0:
        return patches.mean((0, 1))
    return (patches * weights[:, :, None]).sum((0, 1)) / weights.sum()


@torch.inference_mode()
def run(device, manifest):
    rows = [json.loads(line) for line in manifest.open()]
    keys = np.array([r["img_id"] + "_" + r["object_id"] for r in rows])
    out = np.empty((len(rows), 3 * 384), np.float16)
    groups = defaultdict(list)
    existing = {}
    if (CACHE / "dino.npz").exists():
        with np.load(CACHE / "dino.npz") as prev:
            existing = dict(zip(prev["keys"], prev["features"], strict=True))
    for i, r in enumerate(rows):
        if keys[i] in existing:
            out[i] = existing[keys[i]]
        else:
            groups[r["image_path"]].append(i)
    model = (
        AutoModel.from_pretrained(WEIGHTS, local_files_only=True, dtype=torch.float16)
        .to(device)
        .eval()
    )

    def features(xs):
        t = torch.from_numpy(np.array(xs)).to(device, dtype=torch.float16)
        return model(pixel_values=t).last_hidden_state.float().cpu().numpy()

    # Match the original batching, which started before the last screens
    # had arrived. The split depends only on archive order.
    late = set((ROOT / "dino_late.txt").read_text().split())
    batches = []
    for delayed in [False, True]:
        paths = [p for p in groups if (Path(p).stem in late) == delayed]
        batches.extend(paths[j : j + 8] for j in range(0, len(paths), 8))
    start = time.time()
    for j, paths_j in enumerate(batches):
        full = []
        detail = []
        idx = []
        for path in paths_j:
            with Image.open(path) as im:
                im = im.convert("RGB")
                full.append(pixels(im, (224, 392)))
                for i in groups[path]:
                    detail.append(crop(im, coords(rows[i])))
                    idx.append(i)
        f = features(full)
        for k, path in enumerate(paths_j):
            for i in groups[path]:
                out[i, :384] = f[k, 0]
                out[i, 384:768] = pool(f[k, 1:].reshape(28, 16, 384), coords(rows[i]))
        for b in range(0, len(detail), 32):
            v = features(detail[b : b + 32])
            out[idx[b : b + 32], 768:] = v[:, 0]
        if j % 20 == 0:
            print(j, len(batches), int(time.time() - start), flush=True)
    assert np.isfinite(out).all()
    np.savez(CACHE / "dino.npz", keys=keys, features=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.jsonl")
    args = p.parse_args()
    run(args.device, args.manifest)
