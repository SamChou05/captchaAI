"""Map terminal contacts to the observation using dense correspondences.

This step reads the annotated earlier object box and both contact-frame points.
It never reads the observation contact coordinates.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from subset import ids, manifest


def sample(field, points):
    # Both RoMa and the gallery use coordinates from image edges. Pixel i in
    # the reduced grid is centered at (i + 0.5) / grid_size.
    height, width, _ = field.shape
    xy = points * [width, height] - 0.5
    x = xy[..., 0].clip(0, width - 1)
    y = xy[..., 1].clip(0, height - 1)
    x0, y0 = x.astype(int), y.astype(int)
    x1 = np.minimum(width - 1, x0 + 1)
    y1 = np.minimum(height - 1, y0 + 1)
    wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    upper = field[y0, x0] * (1 - wx) + field[y0, x1] * wx
    lower = field[y1, x0] * (1 - wx) + field[y1, x1] * wx
    return upper * (1 - wy) + lower * wy


def candidates(warp, reverse, scale):
    h, w, _ = warp.shape
    y, x = np.mgrid[:h, :w]
    grid = np.stack([(x + 0.5) / w, (y + 0.5) / h], axis=-1).reshape(-1, 2)
    values = warp.reshape(-1, 3)
    predicted = values[:, :2]
    back = sample(reverse, predicted)
    error = np.linalg.norm((grid - back[:, :2]) * scale, axis=1)
    # Use log weights for robust ordering at low confidence.
    quality = (
        np.log(values[:, 2].clip(1e-10))
        + np.log(back[:, 2].clip(1e-10))
        - 0.5 * (error / 0.01) ** 2
    )
    valid = ((predicted >= 0) & (predicted <= 1)).all(axis=1)
    return grid[valid] * scale, predicted[valid] * scale, quality[valid]


def inside(points, box):
    hull = cv2.convexHull(box.astype(np.float32)).reshape(-1, 2)
    select = np.ones(len(points), dtype=bool)
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        dx, dy = b - a
        select &= (dx * (points[:, 1] - a[1]) - dy * (points[:, 0] - a[0])) >= 0
    return select, abs(cv2.contourArea(hull))


def project(xy, matrix):
    coords = np.column_stack((xy, np.ones(len(xy)))) @ matrix.T
    if matrix.shape[0] == 2:
        return coords
    with np.errstate(divide="ignore", invalid="ignore"):
        return coords[:, :2] / coords[:, 2:]


def transfer(src, dst, target, model):
    # Fit in thousandths of a diagonal, for well-conditioned OpenCV inputs.
    a, b = src.astype(np.float32) * 1000, dst.astype(np.float32) * 1000
    q = target * 1000
    middle = q.mean(axis=0)
    checks = np.array([middle, middle + [1.0, 0.0], middle + [0.0, 1.0]])
    if len(a) >= 4:
        methods = {
            "similarity": cv2.estimateAffinePartial2D,
            "affine": cv2.estimateAffine2D,
            "homography": cv2.findHomography,
        }
        for kind in dict.fromkeys((model, "similarity")):
            cv2.setRNGSeed(195)
            matrix, _ = methods[kind](
                a, b, method=cv2.RANSAC, ransacReprojThreshold=4, maxIters=1000
            )
            if matrix is None:
                continue
            point = project(q, matrix)
            transformed = project(checks, matrix)
            if np.isfinite(point).all() and np.isfinite(transformed).all():
                stretches = np.linalg.svd(
                    transformed[1:] - transformed[0], compute_uv=False
                )
                if stretches.min() >= 0.4 and stretches.max() <= 2.5:
                    return point / 1000
    if len(src):
        return target + np.median(dst - src, axis=0)
    return target.copy()


def predictions(fields, terminal, polygon, scale):
    f, b = fields["forward"], fields["backward"]
    obs_xy, end_warp, conf_fwd = candidates(f, b, scale)
    end_xy, obs_warp, conf_bwd = candidates(b, f, scale)
    earlier = np.vstack([obs_xy, obs_warp])
    end = np.vstack([end_warp, end_xy])
    quality = np.concatenate([conf_fwd, conf_bwd])
    inbox, area = inside(earlier, polygon)
    eligible = np.flatnonzero(inbox)
    count = min(512, max(8, len(eligible) // 2))
    box_ids = eligible[np.argsort(quality[eligible])[-count:]]
    radius = max(0.03, 0.5 * np.sqrt(area))
    delta = np.linalg.norm(end - terminal.mean(axis=0), axis=1)
    preference = quality - 0.5 * (delta / radius) ** 2
    local_ids = np.argsort(preference)[-256:]
    # Avoid concentrating all scene samples in one high-texture corner.
    good = np.flatnonzero(quality >= np.median(quality))
    scene_ids = good[np.linspace(0, len(good) - 1, min(len(good), 1024), dtype=int)]

    def fit(ids, model):
        return transfer(end[ids], earlier[ids], terminal, model)

    direct = sample(b, terminal / scale)
    methods = {
        "backward": direct[:, :2] * scale,
        "box_similarity": fit(box_ids, "similarity"),
        "box_homography": fit(box_ids, "homography"),
        "local_affine": fit(local_ids, "affine"),
        "scene_homography": fit(scene_ids, "homography"),
    }
    return {k: (v / scale).tolist() for k, v in methods.items()}, direct[:, 2].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("fields", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    records = []
    for key in ids(args.source):
        m = manifest(args.source, key)
        size = np.array([m["width"], m["height"]])
        diag = np.linalg.norm(size)
        final = m["anchors"][str(m["contact"])]
        target = (
            np.array(
                [
                    [final[k]["x"], final[k]["y"]]
                    for k in ["contact_thumb", "contact_index"]
                ]
            )
            / diag
        )
        box = m["anchors"][str(m["observation"])]["contact_obj_bbox"]["coords"]
        polygon = np.asarray(box).reshape(4, 2) / diag
        with np.load(args.fields / (key + ".npz")) as fields:
            points, conf = predictions(fields, target, polygon, size / diag)
        records.append({"id": key, "points": points, "overlap": conf})
    with args.output.open("w") as f:
        for row in records:
            f.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
