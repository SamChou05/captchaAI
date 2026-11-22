"""Draw conditional proxy points or cache independent validation densities."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

SIDE = 96
DRAWS = 32
SEED = 16287
WEIGHT_SHA = "487beaddd351cd7045170234b0e719e111e80f73ab7055c523fde70b21f96960"


def component(mask, xy):
    x, y = np.floor(np.array(xy) * SIDE).astype(int)
    assert mask.shape == (SIDE, SIDE) and 0 <= x < SIDE and 0 <= y < SIDE
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    assert labels[y, x] > 0
    return labels == labels[y, x]


def source_object(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 128


def reference_region(native):
    # Follow marks.py's contour choice and deepest-point tie break.
    # Use the actual foreground support, including any holes in the object.
    native = native.astype(np.uint8)
    h, w = native.shape
    contours, _ = cv2.findContours(native, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    _, labels = cv2.connectedComponents(native, connectivity=8)
    x0, y0 = contour.reshape(-1, 2)[0]
    largest = labels == labels[y0, x0]
    dt = cv2.distanceTransform(np.pad(largest.astype(np.uint8), 1), cv2.DIST_L2, 5)
    ys, xs = np.where(dt >= dt.max() - 0.001)
    ix = ((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2).argmin()
    center = np.array([(xs[ix] - 0.5) / w, (ys[ix] - 0.5) / h])
    grid = cv2.resize(native * 255, (SIDE, SIDE), interpolation=cv2.INTER_AREA) >= 64
    x, y = (center * SIDE).astype(int)
    grid[y, x] = True
    core = dt[1:-1, 1:-1] >= dt.max() * 0.5
    return component(grid, center), center, core


def create_model(weights, device):
    import torch
    from simulator import ClickSimulator

    class LocalSimulator(ClickSimulator):
        def stem(self, image, mask):
            return super().stem(image.to(device), mask.to(device))

        def decode(self, layers):
            return super().decode(layers).cpu()

    with weights.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == WEIGHT_SHA
    torch.set_num_threads(2)
    model = LocalSimulator(weights)
    model.params = {k: v.to(device) for k, v in model.params.items()}
    return model


def density(model, rgb, region):
    h, w = rgb.shape[:2]
    mask = cv2.resize(
        region.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT
    )
    assert mask.any()
    # First-click model takes the same mask as target and current error.
    scores = model.heatmap(rgb, mask)
    assert np.isfinite(scores).all() and scores.min() >= 0
    grid = cv2.resize(scores, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    grid *= region
    assert grid.sum() > 0
    return grid / grid.sum()


def receiver(root):
    with np.load(root / "marks.npz") as data:
        rows = np.flatnonzero(data["panel"] == 2)
        d = {k: data[k][rows] for k in ("worker", "id", "mask", "x", "y")}
    d["row"] = rows
    d["valid"] = np.isfinite(d["x"])
    assert np.array_equal(d["valid"], np.isfinite(d["y"]))
    assert np.array_equal(d["valid"], d["mask"].any((1, 2)))
    assert len(set(zip(d["worker"], d["id"]))) == len(rows)
    return d


def get_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def fried(model, root, out):
    mapping = json.loads((root / "map.json").read_text())
    d = receiver(root)
    result = {k: d[k] for k in ("worker", "id", "row", "valid")}
    for key in ("x", "y", "uniform_x", "uniform_y"):
        result[key] = np.full((len(d["row"]), DRAWS), np.nan, dtype=np.float32)
    rng = np.random.default_rng(SEED)
    order = np.flatnonzero(d["valid"])
    order = order[np.argsort(d["id"][order], kind="stable")]
    previous = None
    for n, i in enumerate(order, 1):
        id_ = d["id"][i]
        if id_ != previous:
            rgb = get_rgb(root / "ALLSTIMULI" / (mapping[id_] + ".jpeg"))
            previous = id_
        region = component(d["mask"][i], (d["x"][i], d["y"][i]))
        p = density(model, rgb, region)
        for prefix, weights in [("", p), ("uniform_", region)]:
            flat = weights.ravel().astype(float)
            draws = rng.choice(flat.size, DRAWS, p=flat / flat.sum())
            y, x = np.divmod(draws, SIDE)
            assert region[y, x].all()
            result[prefix + "x"][i] = (x + 0.5) / SIDE
            result[prefix + "y"][i] = (y + 0.5) / SIDE
        if n % 100 == 0:
            print("Fried", n, flush=True)
    np.savez_compressed(out, **result)


def reference(model, root, out):
    maps = {}
    paths = sorted((root / "gt").glob("*.png"))
    assert len(paths) == 800
    for path in paths:
        native = source_object(path)
        region, _, _ = reference_region(native)
        rgb = get_rgb(root / "img" / (path.stem + ".jpg"))
        assert rgb.shape[:2] == native.shape
        maps[path.stem] = density(model, rgb, region)
    np.savez_compressed(out, **maps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fried", "reference"])
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = create_model(args.weights, args.device)
    if args.mode == "fried":
        fried(model, args.root, args.output)
    else:
        reference(model, args.root, args.output)
