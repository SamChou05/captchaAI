"""Build small decision records from the source and blinded specialist scores."""

import argparse
import json
from pathlib import Path


def convert(root, split):
    roster = json.loads(split.read_text())
    rows = [
        json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()
    ]
    scores = [
        json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()
    ]
    assert len(scores) == len(rows) == 7127
    for row, pred in zip(rows, scores, strict=True):
        assert row["sample_id"] == pred["sample_id"]
        if not pred["covered"]:
            continue
        a, b, c, d = row["rect"]
        ratio = pred["error_score"] / pred["threshold"]
        assert (ratio > 1) == pred["pred_render_error"]
        info = {k: row[k] for k in ("sample_id", "image_id", "char", "render_error")}
        info.update(roster[row["image_id"]])
        info.update(width=round(c) - int(a), height=round(d) - int(b), ratio=ratio)
        yield info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", type=Path)
    args = p.parse_args()
    for line in convert(args.root, args.split):
        print(json.dumps(line))
