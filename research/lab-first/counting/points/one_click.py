"""Known-positive PASCAL images: point quality, guided box selection, held-out transfer."""

import json

import numpy as np
from scipy.spatial.distance import cdist

from localization import interval, read
from pascal import clicks
from penguins import WORK, digest, points


def inside(clicks, boxes):
    return (
        ((clicks[:, None, :] >= boxes[None, :, :2]) & (clicks[:, None, :] <= boxes[None, :, 2:]))
        .all(2)
        .any(1)
    )


def center_error(xy, boxes):
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    return (cdist(xy, centers) / np.linalg.norm(boxes[:, 2:] - boxes[:, :2] + 1, axis=1)).min(1)


def iou(a, b):
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:], b[:, 2:])
    intersection = np.maximum(hi - lo + 1, 0).prod(2)
    union = (a[:, 2:] - a[:, :2] + 1).prod(1)[:, None] + (b[:, 2:] - b[:, :2] + 1).prod(1) - intersection
    return intersection / union.clip(min=1)


def source_summary():
    table = clicks()
    votes = []
    for entries in table.values():
        for r in entries:
            votes.append(inside(points(r["clicks"]), np.array(r["boxes"])))
    matrix = np.stack(votes)
    return dict(
        images=len(table),
        positive_queries=len(matrix),
        human_clicks=matrix.size,
        human_inside=int(matrix.sum()),
        both_inside=int(matrix.all(1).sum()),
    )


def process(r, d, m):
    wh = np.array([r["width"], r["height"]])
    diag = np.linalg.norm(wh)
    conf = np.asarray(d["score"])[:12]
    xywh = np.asarray(d["boxes"])[:12] * np.tile(wh, 2)
    centers = xywh[:, :2]
    size = xywh[:, 2:]
    bounds = np.column_stack((centers - size / 2, centers + size / 2))
    truth = np.array(r["boxes"])
    gold = iou(bounds, truth).max(1)
    human = points(r["clicks"])
    molmo = points(m["xy"])
    parsed = len(molmo) > 0
    if not parsed:
        molmo = centers[:1]
    locations = {"human": human, "molmo": molmo[:1], "detector": centers[:1], "image_middle": wh[None] / 2}
    basic = {}
    soft = {}
    for method, taps in locations.items():
        hit = inside(taps, truth).mean()
        basic[method + "_inside"] = hit if method != "molmo" or parsed else 0.0
        basic[method + "_center_dist"] = center_error(taps, truth).mean()
        # Combine ranker's score and a Gaussian of distance to the point.
        proximity = np.exp(-0.5 * (cdist(taps, centers) / (0.07 * diag)) ** 2)
        soft[method] = (conf[None, :] * proximity).argmax(1)
        basic[method + "_box_iou50"] = np.mean(gold[soft[method]] >= 0.5)
    basic["hybrid_inside"] = basic["molmo_inside"] if parsed else basic["detector_inside"]
    basic["oracle_box_iou50"] = int(gold.max() >= 0.5)
    basic["molmo_parsed"] = int(parsed)
    # Student predicts overlap to a teacher-selected box. Students share all
    # features, including both automatic models and the known count.
    md = cdist(centers, molmo[:1]).ravel() / diag
    top = cdist(centers, centers[:1]).ravel() / diag
    f = np.column_stack(
        [
            np.ones(len(conf)),
            conf,
            conf / conf[0],
            1 / (1 + np.arange(len(conf))),
            size / wh,
            (size / wh).prod(1),
            np.linalg.norm(centers - wh / 2, axis=1) / diag,
            md,
            top,
            np.exp(-0.5 * (md / 0.07) ** 2),
            np.exp(-0.5 * (top / 0.07) ** 2),
            np.arange(len(conf)) < len(truth),
            np.full(len(conf), len(truth) / 10),
        ]
    )
    pairwise = iou(bounds, bounds)
    outcomes = np.array(
        [
            pairwise[soft["detector"][0]],
            pairwise[soft["molmo"][0]],
            pairwise[soft["human"][0]],
            pairwise[soft["human"][1]],
            gold,
        ]
    )
    return dict(
        disagree=soft["detector"][0] != soft["molmo"][0],
        basic=basic,
        features=f,
        outcomes=outcomes,
        truth=gold,
        fold=int(digest(r["id"].encode()), 16) % 5,
        k=len(truth),
    )


def transfer(data, budget=32):
    folds = np.array([t["fold"] for t in data])
    rng = np.random.default_rng(101)
    outputs = np.zeros((len(data), 4))
    # Per image, predict the localization utility of each of the 12 proposals.
    # The point is revealed on training images only.
    for f in range(5):
        pool = np.flatnonzero(folds != f)
        test = np.flatnonzero(folds == f)
        for _ in range(50):
            chosen = rng.choice(pool, budget, replace=False)
            labels = []
            for i in chosen:
                labels.append(data[i]["outcomes"][[0, 1, rng.choice([2, 3]), 4]].T)
            labels = np.concatenate(labels)
            x = np.concatenate([data[i]["features"] for i in chosen])
            coeff = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ labels)
            for i in test:
                selected = (data[i]["features"] @ coeff).argmax(0)
                outputs[i] += data[i]["truth"][selected] >= 0.5
    outputs /= 50
    return dict(
        budget=budget,
        box_iou50_pct=dict(zip(("detector", "molmo", "human", "oracle"), 100 * outputs.mean(0))),
        human_minus_detector=delta(outputs[:, 2] - outputs[:, 0]),
        human_minus_molmo=delta(outputs[:, 2] - outputs[:, 1]),
    )


def delta(scores):
    return dict(pp=100 * scores.mean(), interval=interval(scores, np.arange(len(scores))))


def immediate(rows):
    by = {k: np.array([r["basic"][k] for r in rows]) for k in rows[0]["basic"]}
    estimates = {k: float(x.mean()) for k, x in by.items()}
    pairs = {}
    for model in ["detector", "molmo"]:
        for metric in ["inside", "box_iou50"]:
            pairs[metric + "_human_minus_" + model] = delta(by["human_" + metric] - by[model + "_" + metric])
    pairs["inside_human_minus_hybrid"] = delta(by["human_inside"] - by["hybrid_inside"])
    return dict(n_images=len(rows), estimates=estimates, contrasts=pairs)


def main():
    rows = json.loads((WORK / "pascal.json").read_text())
    d = read("dino")
    m = read("molmo_pascal")
    assert len(rows) == len(m) and len(rows) == len({r["id"] for r in rows})
    data = [process(r, d[r["id"]], m[r["id"]]) for r in rows]
    result = dict(
        corpus=source_summary(),
        all=immediate(data),
        discordant=immediate([r for r in data if r["disagree"]]),
        single=immediate([r for r in data if r["k"] == 1]),
        multiple=immediate([r for r in data if r["k"] > 1]),
        transfer=transfer(data),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
