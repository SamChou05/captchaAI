"""Score four Qwen in-context conditions on one cross-domain decision per person."""

import json
import sys

import numpy as np

from analyze import scores
from prepare import CACHE, ROOT, read


def score():
    keys = read(CACHE / "key.jsonl")
    data = read(ROOT / "qwen_target.jsonl")
    y = np.array([r["target_y"] for r in keys])
    uid = np.arange(len(y))
    assert np.array_equal([x["uid"] for x in data], uid)
    p = {k: np.array([r[k] for r in data]) for k in ["none", "real", "wrong", "auto"]}
    return scores(y, uid, p, [("real", "none"), ("real", "wrong"), ("real", "auto")])


if __name__ == "__main__":
    report = score()
    path = ROOT / "direct.json"
    if "--check" in sys.argv:
        assert json.loads(path.read_text()) == report
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    for k, stats in report["metrics"].items():
        print(k, stats["correct"])
