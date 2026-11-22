"""Extract automatic structural and raster features without reading flaw labels."""

import csv
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sample import BASE, objects, votes


def words(text):
    return re.findall(r"\w+", str(text).lower())


def structure(items):
    boxes = []
    expected = Counter()
    for elem in items:
        pos = elem["positionAndSize"]["normalized"]
        x, y, w, h = [float(pos[k]) for k in ("x", "y", "width", "height")]
        words_here = words(elem.get("textContent", ""))
        expected.update(words_here)
        kind = "text" if elem["type"] == "TEXT_BOX" else "object"
        if w * h > 0:
            boxes.append((x, y, x + w, y + h, w * h, kind))
    features = {
        "elements": len(items),
        "terms": sum(expected.values()),
        "text_boxes": sum(row[-1] == "text" for row in boxes),
        "object_area": sum(row[-2] for row in boxes),
        "offscreen": sum(
            x < 0 or y < 0 or right > 1 or bottom > 1
            for x, y, right, bottom, _, _ in boxes
        ),
    }
    overlaps = {"all": [], "object_object": [], "object_text": [], "text_text": []}
    for a, b in itertools.combinations(boxes, 2):
        area = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(
            min(a[3], b[3]) - max(a[1], b[1]), 0
        )
        if area > 0:
            values = (area, area / min(a[4], b[4]), area / (a[4] + b[4] - area))
            overlaps["all"].append(values)
            overlaps["_".join(sorted([a[-1], b[-1]]))].append(values)
    for name, rows in overlaps.items():
        features[f"{name}_overlaps"] = len(rows)
        for i, key in enumerate(["area", "cover", "iou"]):
            features[f"{name}_{key}"] = max((row[i] for row in rows), default=0.0)
    return features, expected


def raster(key, expected):
    words_seen = Counter()
    conf = []
    with open("ocr/" + key + ".tsv") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if float(row["conf"]) >= 0:
                words_seen.update(words(row["text"]))
                conf.append(float(row["conf"]))
    correct = sum((words_seen & expected).values())
    image = cv2.imread(str(BASE / "images" / f"slide_{key}.png"), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 50, 150)
    features = {
        "recovered": correct / max(1, sum(expected.values())),
        "unread_terms": sum(expected.values()) - correct,
        "precision": correct / max(1, sum(words_seen.values())),
        "mean_conf": np.mean(conf) if conf else 0,
        "low_conf": sum(c < 45 for c in conf) / max(1, len(conf)),
        "edges": edges.mean(),
        "std": small.std(),
        "edge_concentration": cv2.blur(edges, (24, 24)).std(),
    }
    return features, small


def extract(key):
    feats, expected = structure(objects(key))
    visual, small = raster(key, expected)
    feats.update(visual)
    return feats, small


def main():
    cv2.setNumThreads(1)
    data = pd.DataFrame(
        map(json.loads, Path("manifest.jsonl").read_text().splitlines())
    )
    rows = []
    for original, group in data.groupby("original"):
        base, image = extract(original)
        for row in group.itertuples():
            feats, raster = extract(row.id) if row.id != original else (base, image)
            diff = cv2.absdiff(image, raster)
            changes = {f"d_{k}": v - base[k] for k, v in feats.items()}
            rows.append(
                {
                    "id": row.id,
                    **feats,
                    **changes,
                    "difference": diff.mean(),
                    "changed": (diff > 16).mean(),
                }
            )
    measurements = data.merge(
        pd.DataFrame(rows), on="id", how="left", validate="one_to_one"
    )
    # Append the panel labels only after all predictors have been computed.
    measurements["votes"] = measurements.id.map(votes)
    measurements.to_csv(
        "measurements.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    main()
