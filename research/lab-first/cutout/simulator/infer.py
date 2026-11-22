"""Sample foreground points from RClicks and compare unmasked maps to released metrics."""

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from simulator import ClickSimulator

SOURCE_SHA256 = "487beaddd351cd7045170234b0e719e111e80f73ab7055c523fde70b21f96960"
DATA = {"GrabCut": ("data_GT", "boundary_GT"), "Berkeley": ("images", "masks")}


def by_stem(path):
    return {
        f.stem: f
        for f in path.iterdir()
        if f.suffix.lower() in {".png", ".jpg", ".bmp"}
    }


def first_points(repo):
    result = defaultdict(list)
    with (repo / "datasets/clicks.csv").open() as file:
        for row in csv.DictReader(file):
            if row["dataset"] in DATA and row["click_type"] == "first":
                point = [int(row[k]) for k in ("x", "y", "w", "h")]
                result[row["dataset"], row["full_stem"]].append(point)
    return result


def reference(repo, dataset):
    path = repo / "experiments/eval_cm" / f"{dataset}_per_image.csv"
    with path.open() as file:
        return {
            r["full_stem"]: r
            for r in csv.DictReader(file)
            if r["model_name"] == "cm" and r["click_type"] == "first"
        }


def evaluate(raw, clicks):
    h, w = raw.shape
    x, y, widths, heights = np.array(clicks).T
    assert (widths == w).all() and (heights == h).all()
    xs, ys = x.clip(0, w - 1), y.clip(0, h - 1)
    prob = (raw - raw.min()) / (raw.max() - raw.min())
    prob /= prob.sum() + 1e-9
    nss = (prob - prob.mean()) / (prob.std() + 1e-9)
    return {"nss": float(nss[ys, xs].mean()), "pde": float(prob[ys, xs].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.weights.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SOURCE_SHA256
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = ClickSimulator(args.weights)
    rng = np.random.default_rng(42)
    humans = first_points(args.repo)
    probability, raw_maps = {}, {}
    points, metrics = [], []
    start = time.monotonic()
    for dataset, (rgbdir, maskdir) in DATA.items():
        folder = args.datasets / dataset
        images = by_stem(folder / rgbdir)
        masks = by_stem(folder / maskdir)
        ref = reference(args.repo, dataset)
        assert images.keys() == masks.keys() == ref.keys()
        for stem in sorted(images):
            rgb = cv2.cvtColor(cv2.imread(str(images[stem])), cv2.COLOR_BGR2RGB)
            labels = cv2.imread(str(masks[stem]))[:, :, 0]
            foreground = (labels == 1) | (labels > 128)
            assert rgb.shape[:2] == foreground.shape and foreground.any()
            raw = model.heatmap(rgb, foreground)
            assert raw.shape == foreground.shape and np.isfinite(raw).all()
            prob = raw * foreground
            assert prob.min() >= 0 and prob.sum() > 0
            prob /= prob.sum()
            flat = prob.ravel().astype(np.float64)
            flat /= flat.sum()
            h, w = prob.shape
            picks = rng.choice(len(flat), size=128, replace=True, p=flat)
            yy, xx = np.divmod(picks, w)
            assert foreground[yy, xx].all()
            mode = divmod(int(prob.argmax()), w)
            p = flat.reshape(h, w)
            mean = [
                float(p.sum(axis=0) @ np.arange(w)),
                float(p.sum(axis=1) @ np.arange(h)),
            ]
            xy = np.stack((xx, yy), axis=1).tolist()
            key = f"{dataset}/{stem}"
            probability[key] = prob
            raw_maps[key] = raw
            points.append({"dataset": dataset, "stem": stem, "points": xy})
            record = evaluate(raw, humans[dataset, stem])
            stats = dict(
                dataset=dataset,
                stem=stem,
                width=w,
                height=h,
                mode=[mode[1], mode[0]],
                mean=mean,
                human_clicks=len(humans[dataset, stem]),
                published_nss=float(ref[stem]["nss"]),
                published_pde=float(ref[stem]["pde"]),
                **record,
            )
            metrics.append(stats)
            if len(points) < 4 or len(points) % 10 == 0:
                print(
                    len(points),
                    stem,
                    record["nss"],
                    stats["published_nss"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    output = args.out
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in [("points", points), ("metrics", metrics)]:
        with (output / (name + ".jsonl")).open("w") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    np.savez(output / "heatmaps.npz", **probability)
    np.savez(output / "raw_heatmaps.npz", **raw_maps)


if __name__ == "__main__":
    main()
