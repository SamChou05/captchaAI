"""Predict precontact positions from terminal contacts, using no precontact points."""

import argparse
import json
import sys

import cv2
import numpy as np
from PIL import Image

from fetch import CACHE, ROOT, events, images, manifest, path

POINTS = ["contact_thumb", "contact_index"]


def pair(anchor):
    return np.array([[anchor[k]["x"], anchor[k]["y"]] for k in POINTS])


def setup(record):
    eid = record["id"]
    m = manifest(eid)
    obs = m["anchors"][str(m["observation"])]
    end = m["anchors"][str(m["contact"])]
    box = obs.get("contact_obj_bbox")
    box = np.array(box["coords"]).reshape(4, 2) if box else None
    with Image.open(path(images(m)[0])) as f:
        size = np.array(f.size)
    factor = size / [m["width"], m["height"]]
    final = pair(end) * factor
    return m, size, final, box * factor if box is not None else None


def video(m):
    frames = []
    for name in images(m):
        with Image.open(path(name)) as f:
            frames.append(np.asarray(f.convert("RGB")))
    return np.stack(frames)


def map_to_start(start, end, query):
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    if len(start) < 3:
        return query + np.median(start - end, axis=0) if len(start) else query.copy()
    cv2.setRNGSeed(150)
    mat, _ = cv2.estimateAffinePartial2D(
        end, start, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=1000
    )
    if (
        mat is None
        or not np.isfinite(mat).all()
        or not 0.4 < np.linalg.norm(mat[0, :2]) < 2.5
    ):
        return query + np.median(start - end, axis=0)
    return query @ mat[:, :2].T + mat[:, 2]


def points(box):
    # Polygon corners need not come in a fixed orientation; sample by hull.
    corners = cv2.boxPoints(cv2.minAreaRect(box.astype(np.float32)))
    t = np.linspace(0.12, 0.88, 5)
    return np.array(
        [
            corners[0] + x * (corners[1] - corners[0]) + y * (corners[3] - corners[0])
            for x in t
            for y in t
        ]
    )


def sift(clip, query, box):
    algo = cv2.SIFT_create()
    a, desc = algo.detectAndCompute(cv2.cvtColor(clip[0], cv2.COLOR_RGB2GRAY), None)
    b, other = algo.detectAndCompute(cv2.cvtColor(clip[-1], cv2.COLOR_RGB2GRAY), None)
    if desc is None or other is None or len(b) < 2:
        return query, query
    matches = cv2.BFMatcher().knnMatch(desc, other, k=2)
    keep = [x for x, y in matches if x.distance < 0.75 * y.distance]
    if len(keep) < 3:
        return query, query
    first = np.array([a[x.queryIdx].pt for x in keep])
    last = np.array([b[x.trainIdx].pt for x in keep])
    center = box.mean(0)
    close = np.argsort(np.linalg.norm(first - center, axis=-1))[:16]
    return map_to_start(first, last, query), map_to_start(
        first[close], last[close], query
    )


def run(device, weights):
    import torch

    sys.path.insert(0, str(CACHE / "co-tracker-main"))
    from cotracker.predictor import CoTrackerPredictor

    model = (
        CoTrackerPredictor(checkpoint=weights, offline=True, window_len=60)
        .to(device)
        .eval()
    )

    def predict(frames, xy):
        obs = torch.tensor(
            np.column_stack([np.zeros(len(xy)), xy]), dtype=torch.float32, device=device
        )[None]
        x = torch.tensor(frames.copy(), dtype=torch.float32, device=device).permute(
            0, 3, 1, 2
        )[None]
        with torch.inference_mode():
            track, seen = model(x, queries=obs)
        return track[0, -1].cpu().numpy(), seen[0, -1].cpu().numpy()

    out = ROOT / "tracks.jsonl"
    done = (
        {json.loads(s)["id"] for s in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    with out.open("a") as fd:
        for rec in events():
            if rec["id"] in done:
                continue
            m, size, final, box = setup(rec)
            if box is None:
                continue
            clip = video(m)
            grid = points(box)
            floor = (
                np.array(
                    [
                        [x, y]
                        for x in np.linspace(0.1, 0.9, 5)
                        for y in np.linspace(0.1, 0.9, 5)
                    ]
                )
                * size
            )
            dest, visible = predict(clip, np.vstack([grid, floor]))
            back, vis = predict(clip[::-1], final)
            mask = visible[:25].astype(bool)
            if sum(mask) < 3:
                mask[:] = True
            global_, local = sift(clip, final, box)
            data = {
                "backward": back,
                "object": map_to_start(grid[mask], dest[:25][mask], final),
                "scene": map_to_start(floor, dest[25:], final),
                "sift": global_,
                "sift_local": local,
            }
            row = {
                "id": rec["id"],
                "points": {k: (v / size).tolist() for k, v in data.items()},
                "back_visible": vis.tolist(),
                "grid_visible": int(visible[:25].sum()),
            }
            fd.write(json.dumps(row) + "\n")
            fd.flush()
            done.add(rec["id"])
            if len(done) % 10 == 0:
                print(len(done), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--weights", default="cache/track/scaled_offline.pth")
    args = p.parse_args()
    run(args.device, args.weights)
