"""Candidate features available from a single click and SAM's own predictions."""

import numpy as np


def divide(num, den):
    return num / np.maximum(1, den)


def overlap(masks, truth):
    target = truth > 128
    valid = truth != 128
    hit = (masks & target).sum(axis=(-2, -1), dtype=np.int32)
    predicted = (masks & valid).sum(axis=(-2, -1), dtype=np.int32)
    return divide(hit, predicted + target.sum() - hit).astype("float32")


def describe(logits, scores, xy, stability):
    """Input B×4 logits at native resolution. Features never receive ground truth."""
    masks = logits > 0
    n, count, h, w = masks.shape
    columns = masks.sum(axis=-2, dtype=np.int32)
    rows = masks.sum(axis=-1, dtype=np.int32)
    area = rows.sum(axis=-1)
    occupied_x, occupied_y = columns > 0, rows > 0
    x0 = occupied_x.argmax(axis=-1)
    x1 = w - occupied_x[:, :, ::-1].argmax(axis=-1)
    y0 = occupied_y.argmax(axis=-1)
    y1 = h - occupied_y[:, :, ::-1].argmax(axis=-1)
    x1[area == 0] = 0
    y1[area == 0] = 0
    width, height = x1 - x0, y1 - y0
    xmid, ymid = x0 + width / 2, y0 + height / 2
    xaxis, yaxis = np.arange(w) + 0.5, np.arange(h) + 0.5
    centroid_x = divide((columns * xaxis).sum(-1), area)
    centroid_y = divide((rows * yaxis).sum(-1), area)
    cx, cy = xy[:, 0, None] + 0.5, xy[:, 1, None] + 0.5
    border = rows[:, :, 0] + rows[:, :, -1] + columns[:, :, 0] + columns[:, :, -1]
    diagonal = np.hypot(w, h)
    edges = np.stack([cx, cy, w - cx, h - cy], axis=-1).min(-1)
    x, y = xy.T
    nidx = np.arange(n)
    # Distance along the horizontal and vertical line through the tap to the first
    # exterior pixel. Also include the image edge for masks covering a whole line.
    row = masks[nidx, :, y, :]
    col = masks[nidx, :, :, x]
    near_x = np.where(row, w, np.abs(xaxis - cx[:, :, None])).min(axis=-1)
    near_y = np.where(col, h, np.abs(yaxis - cy[:, :, None])).min(axis=-1)
    result = {
        "sam_score": scores,
        "token": np.arange(count)[None, :],
        "area_fraction": area / (w * h),
        "box_width": width / w,
        "box_height": height / h,
        "box_area": width * height / (w * h),
        "fill_ratio": divide(area, width * height),
        "box_center_x": xmid / w,
        "box_center_y": ymid / h,
        "centroid_x": centroid_x / w,
        "centroid_y": centroid_y / h,
        "point_x": cx / w,
        "point_y": cy / h,
        "image_aspect": w / h,
        "distance_to_image_edge": edges / diagonal,
        "distance_to_box_center": np.hypot(cx - xmid, cy - ymid) / diagonal,
        "distance_to_centroid": np.hypot(cx - centroid_x, cy - centroid_y) / diagonal,
        "distance_to_box_edge": np.minimum.reduce([cx - x0, x1 - cx, cy - y0, y1 - cy])
        / diagonal,
        "point_axial_clearance": np.minimum(np.minimum(near_x, near_y), edges)
        / diagonal,
        "mask_contains_point": masks[nidx, :, y, x],
        "image_border_coverage": border / (2 * (w + h)),
        "lowres_stability": stability,
        "score_below_max": scores[:, :3].max(axis=1, keepdims=True) - scores,
        "area_relative_to_max": divide(area, area[:, :3].max(axis=1, keepdims=True)),
    }
    pairwise = np.ones((n, count, count))
    for i in range(count):
        for j in range(i):
            both = (masks[:, i] & masks[:, j]).sum(axis=(-1, -2), dtype=np.int32)
            iou = divide(both, area[:, i] + area[:, j] - both)
            pairwise[:, i, j] = pairwise[:, j, i] = iou
    # The three ambiguity masks can be scored without loading the single-mask output.
    for i in range(3):
        result[f"overlap_token_{i}"] = pairwise[:, :, i]
        result[f"area_token_{i}"] = area[:, i, None] / (w * h)
        result[f"score_token_{i}"] = scores[:, i, None]
    matrix = np.stack(
        [np.broadcast_to(v, (n, count)) for v in result.values()], axis=-1
    )
    return np.array(list(result)), matrix.astype("float32")
