"""Grade an independent blinded reader on model-disagreement photos and controls."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import admissible, boot, coordinates, interval, panels, point_hits


def reader():
    order = json.loads(Path("order.json").read_text())
    with Path("answers.csv").open() as f:
        answers = list(csv.reader(f))
    assert len(order) == len(answers) == 64
    out = {}
    for j, (k, x, y, edit) in enumerate(answers):
        assert j + 1 == int(k) and edit in ("0", "1")
        p = np.array([float(x), float(y)]) / 100
        assert (p >= 0).all() and (p <= 1).all()
        out[order[j]] = int(coordinates(p))
    return out


def cohort(ids, marks, points):
    records = []
    for uid in sorted(ids):
        early, _, v, _ = marks[uid]
        key = admissible(early, 2)
        nonempty = (v["point"] >= 0).mean()
        human = point_hits(key, v["point"]).mean()
        yes = key[points[uid]]
        records.append([nonempty, human, nonempty * yes, yes])
    a, b, c, d = np.array(records).T
    w = boot(len(a))
    return {
        "photos": len(a),
        "raw_model_hits": int(d.sum()),
        "human_given_nonempty": interval(b, a, w),
        "model_given_nonempty": interval(c, a, w),
        "human_minus_model": interval(b - c, a, w),
    }


if __name__ == "__main__":
    panels_by_id = panels(sys.argv[1])
    points = reader()
    subsets = json.loads(Path("difficulty.json").read_text())["subsets"]
    s = {k: set(v["ids"]) for k, v in subsets.items()}
    s["controls"] = set(points) - set.union(*s.values())
    print(
        json.dumps({k: cohort(v, panels_by_id, points) for k, v in s.items()}, indent=2)
    )
