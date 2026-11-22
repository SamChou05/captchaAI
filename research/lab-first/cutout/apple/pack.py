"""Package and verify Apple Vision label lookups and native-resolution soft masks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DIRS = {
    "GrabCut": ("data_GT", "boundary_GT", ".bmp", 50),
    "Berkeley": ("images", "masks", ".png", 100),
}


def gt(path):
    with Image.open(path) as im:
        # RClicks reads OpenCV BGR channel zero.
        blue = np.asarray(im.convert("RGB"))[:, :, 2]
    return (blue > 128) | (blue == 1), blue != 128


def iou(pred, truth, valid):
    return float(
        np.count_nonzero(pred & truth & valid)
        / np.count_nonzero((pred | truth) & valid)
    )


def pack(record, raw, output, folder, dirs):
    images, masks, ext, _ = dirs
    src = folder / images / record["source"]
    sub = raw / src.stem
    with Image.open(src) as im:
        width, height = im.size
        assert im.getexif().get(274, 1) == 1
    assert (width, height) == (record["width"], record["height"])
    if record["observations"]:
        nh, nw = record["native_height"], record["native_width"]
        native = np.fromfile(sub / "labels.u8", dtype=np.uint8).reshape(nh, nw)
    else:
        nh = nw = 512
        native = np.zeros((nh, nw), dtype=np.uint8)
    ids = np.array(record["ids"], dtype=np.uint8)
    assert set(np.unique(native)) == {0, *ids}
    # Map center of original pixel to normalized coordinate, with top-left origin.
    xs = ((np.arange(width) + 0.5) * nw / width).astype(int)
    ys = ((np.arange(height) + 0.5) * nh / height).astype(int)
    lookup = native[np.ix_(ys, xs)]

    def load(key):
        return np.fromfile(sub / f"{key}.f32", dtype="<f4").reshape(height, width)

    if len(ids):
        soft = np.stack([load(i) for i in ids])
        combined = soft[0] if len(ids) == 1 else load("all")
    else:
        soft = np.empty((0, height, width), dtype=np.float32)
        combined = np.zeros((height, width), dtype=np.float32)
    for a in [soft, combined]:
        assert (
            np.isfinite(a).all()
            and a.min(initial=0) >= -1e-5
            and a.max(initial=0) <= 1.00001
        )
    key = src.stem
    file = output / "masks" / f"{key}.npz"
    arrays = {
        "native": native,
        "lookup": lookup,
        "ids": ids,
        "masks": soft,
        "all_foreground": combined,
    }
    np.savez_compressed(file, **arrays)
    with np.load(file) as check:
        assert all(np.array_equal(x, check[k]) for k, x in arrays.items())
    path = output / "maps" / f"{key}.png"
    Image.fromarray(lookup).save(path)
    with Image.open(path) as im:
        assert np.array_equal(np.asarray(im), lookup)
    truth, good = gt(folder / masks / (key + ext))
    assert truth.shape == lookup.shape
    per = [iou(m >= 0.5, truth, good) for m in soft]
    size = [int((m >= 0.5).sum()) for m in soft]
    cross = [
        iou(m >= 0.5, lookup == idx, np.ones_like(good)) for idx, m in zip(ids, soft)
    ]
    record.update(
        sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        scaled_area=size,
        iou_by_id=per,
        all_iou=iou(combined >= 0.5, truth, good),
        largest_iou=per[np.argmax(size)] if per else 0.0,
        best_iou=max(per, default=0.0),
        lookup_vs_scaled_iou=cross,
    )


def main(raw, data, dataset, output):
    for d in ("maps", "masks"):
        (output / d).mkdir(exist_ok=True, parents=True)
    manifest = json.loads((raw / "manifest.json").read_text())
    dirs = DIRS[dataset]
    assert len(manifest) == len({Path(r["source"]).stem for r in manifest}) == dirs[3]
    for row in manifest:
        pack(row, raw, output, data / dataset, dirs)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("--data", type=Path, default=ROOT.parent / "datasets")
    ap.add_argument("--dataset", choices=DIRS, default="GrabCut")
    ap.add_argument("--output", type=Path, default=ROOT)
    main(**vars(ap.parse_args()))
