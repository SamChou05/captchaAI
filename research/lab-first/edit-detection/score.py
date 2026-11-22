"""Join recorded image-only model points to edit keys for scoring."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def read_points(records, group):
    rows = [json.loads(r) for r in (records / group).read_text().splitlines()]
    out = {row.pop("file"): row for row in rows}
    assert len(rows) == len(out) == 70
    return out


def qwen_point(text):
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    x, y = map(int, text.split(","))
    assert 0 <= x <= 1000 and 0 <= y <= 1000
    return x / 1000, y / 1000


def main(folder, records):
    specialist = read_points(records, "specialist.jsonl")
    qwen = read_points(records, "qwen-points.jsonl")
    assert qwen.keys() == specialist.keys()
    codex = json.loads((records / "codex.json").read_text())
    warwick = defaultdict(lambda: {"mask": [], "largest_cell": [], "touched_cell": []})
    adobe = defaultdict(lambda: {"mask": 0, "defect": 0})
    paired = []
    for file, points in specialist.items():
        is_warwick = bool(re.fullmatch(r"[A-F]5.png", file))
        points["qwen"] = qwen_point(qwen[file]["text"])
        points["center"] = (0.5, 0.5)
        if is_warwick:
            scene = file[0]
            original, edited = [
                np.array(
                    Image.open(folder / f"{scene}{k}.png").convert("RGB"),
                    dtype=np.int16,
                )
                for k in "15"
            ]
            mask = np.max(np.abs(edited - original), axis=2) > 10
            points["codex"] = (
                (codex[scene][0] + 0.5) / 640,
                (codex[scene][1] + 0.5) / 426,
            )
            ys, xs = np.nonzero(mask)
            h, w = mask.shape
            cells = np.bincount((ys * 3 // h) * 4 + xs * 4 // w, minlength=12)
        else:
            mask = np.array(Image.open(folder / "test/masks" / file)) > 0
            defect = (np.array(Image.open(folder / "test/labels" / file)) > 0) & mask
            h, w = mask.shape
        passed = {}
        for model, (x, y) in points.items():
            col, row = min(int(x * w), w - 1), min(int(y * h), h - 1)
            if is_warwick:
                result = warwick[model]
                grid = (row * 3 // h) * 4 + col * 4 // w
                if mask[row, col]:
                    result["mask"].append(scene)
                if grid == cells.argmax():
                    result["largest_cell"].append(scene)
                if cells[grid] > 0:
                    result["touched_cell"].append(scene)
            else:
                adobe[model]["mask"] += int(mask[row, col])
                adobe[model]["defect"] += int(defect[row, col])
                if mask[row, col]:
                    passed[model] = int(defect[row, col])
        if "trufor" in passed and "adobe" in passed:
            paired.append([passed["adobe"], passed["trufor"]])
    paired = np.asarray(paired)
    delta = paired[:, 0] - paired[:, 1]
    rng = np.random.default_rng(2293)
    ci = np.quantile(rng.choice(delta, size=(5000, len(delta))).mean(1), [0.025, 0.975])
    comparison = {
        "n": len(delta),
        "adobe": int(paired[:, 0].sum()),
        "trufor": int(paired[:, 1].sum()),
        "adobe_only": int((delta == 1).sum()),
        "trufor_only": int((delta == -1).sum()),
        "difference": float(delta.mean()),
        "ci": ci.tolist(),
    }
    print(
        json.dumps(
            {"warwick_n6": warwick, "adobe_n64": adobe, "both_pass": comparison},
            indent=2,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
