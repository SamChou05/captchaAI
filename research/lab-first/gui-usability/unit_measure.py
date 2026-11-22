"""Extract image differences and link blinded judgments to published requirements."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


def differences(z, paths, xy):
    frames = []
    for name in paths:
        raw = Image.open(io.BytesIO(z.read(name))).convert("RGB")
        assert raw.size == (1920, 1080)
        im = raw.resize((576, 324), Image.Resampling.LANCZOS)
        frames.append(np.asarray(im).astype("int16"))
    diff = abs(frames[0] - frames[1])
    cx, cy = np.rint(np.array(xy) * 0.3).astype(int)
    changed = diff.max(axis=2) > 10
    local = changed[max(0, cy - 12) : cy + 13, max(0, cx - 12) : cx + 13]
    return {
        "changed_fraction": changed.mean(),
        "mean_absolute_change": diff.mean(),
        "local_change": local.mean(),
    }


def measure():
    cases = json.loads(Path("unit_cases.json").read_text())
    reader = {}
    for split in ("train", "test"):
        with Path("unit_reader", split, "answers.csv").open() as f:
            answers = list(csv.DictReader(f))
        assert [int(r["question"]) for r in answers] == [
            r["question"] for r in cases if r["split"] == split
        ]
        for row in answers:
            value, clear = int(row["feasible"]), int(row["clear"])
            assert value in (0, 1) and clear in (0, 1)
            reader[int(row["question"])] = value, clear
    rows = []
    with ZipFile("unit.zip") as z:
        for r in cases:
            item = {
                k: r[k]
                for k in (
                    "question",
                    "web",
                    "task_id",
                    "split",
                    "label",
                    "agent",
                    "n_actions",
                )
            }
            item.update(differences(z, r["paths"], r["xy"]))
            item["task_words"] = len(r["task"].split())
            item["expected_words"] = len(r["expected"].split())
            item["reader"], item["clear"] = reader[r["question"]]
            rows.append(item)
    with open("unit_features.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    measure()
