"""Evaluate model locations using full-resolution held-out maps or human defect boxes."""

from pathlib import Path
import csv, json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
WORK = ROOT / ".work"
OUT = ROOT / "results"


def items(external=False):
    if external:
        return list(csv.DictReader(open(DATA / "sdg_items.csv")))
    return [r for r in csv.DictReader(open(DATA / "items.csv")) if r["split"] == "test"]


def predictions(rows, external):
    file = "external.npz" if external else "predictions.npz"
    arms = dict(np.load(OUT / file))
    # Columns x,y,predicted severity. Center has no scalar prediction.
    arms["center"] = np.tile([0.5, 0.5, np.nan], (1, len(rows), 1))
    prefix = "sdg_" if external else ""
    qwen = {
        r["id"]: list(map(float, r["output"].split(",")))
        for r in map(json.loads, open(DATA / (prefix + "qwen.jsonl")))
    }
    arms["qwen_direct"] = np.array([[qwen[r["id"]] for r in rows]]) / [1000, 1000, 4]
    path = DATA / (prefix + "imagedoctor.jsonl")
    if path.exists():
        doc = {r["id"]: r["point"] for r in map(json.loads, open(path))}
        # Flag missing generation as no location; score zero credit.
        arms["imagedoctor"] = np.array(
            [[(doc.get(r["id"]) or [-1, -1]) + [np.nan] for r in rows]]
        )
    return arms


def main():
    for external in [False, True]:
        rows = items(external)
        arms = predictions(rows, external)
        tested = {
            name: np.zeros(a.shape[:2], dtype=np.float32) for name, a in arms.items()
        }
        for i, r in enumerate(rows):
            if external:
                boxes = np.array(json.loads(r["boxes"]), float) / 1000.0
            else:
                heat = np.asarray(Image.open(WORK / "maps" / (r["id"] + ".png")))
            for name, arr in arms.items():
                points = arr[:, i, :2]
                if external:
                    hit = (points[:, None] >= boxes[None, :, :2]) & (
                        points[:, None] <= boxes[None, :, 2:]
                    )
                    score = hit.all(axis=2).any(axis=1)
                else:
                    x, y = (points * 512).astype(int).clip(0, 511).T
                    score = heat[y, x] / 255.0
                tested[name][:, i] = np.where(points[:, 0] >= 0, score, 0)
        np.savez_compressed(
            OUT / ("sdg_hits.npz" if external else "rich_hits.npz"), **tested
        )


if __name__ == "__main__":
    main()
