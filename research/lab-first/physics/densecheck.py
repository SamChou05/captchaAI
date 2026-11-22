"""Validate score and sibling-order fidelity for a fixed subset."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def raw():
    ids = list(json.loads(Path("probedense.json").read_text()))
    files = {"48x480": "probedense", "8x224": "probe8", "4x480": "probe4"}
    return {
        "ids": ids,
        "scores": {
            k: [float(np.load(f"{src}/{i}.npz")["score"]) for i in ids]
            for k, src in files.items()
        },
    }


def results(data):
    ref = np.array(data["scores"]["48x480"])
    names = np.array(data["ids"]).reshape(-1, 2).astype(int)
    rows = json.loads(Path("records.json").read_text())
    pairs = {(r["a"], r["b"]) for r in rows}
    assert len(names) == 8 and all(tuple(p) in pairs for p in names)
    out = {}
    for key, score in data["scores"].items():
        x = np.array(score)
        agree = np.sign(ref[::2] - ref[1::2]) == np.sign(x[::2] - x[1::2])
        out[key] = {
            "count": len(x),
            "matches": int(agree.sum()),
            "pairs": len(agree),
            "mean_abs_error": float(np.mean(abs(ref - x))),
            "pearson": float(np.corrcoef(ref, x)[0, 1]),
            "spearman": float(spearmanr(ref, x).statistic),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    opts = parser.parse_args()
    src = Path("dense-scores.json")
    if opts.extract:
        src.write_text(json.dumps(raw(), indent=2) + "\n")
    Path("densecheck.json").write_text(
        json.dumps(results(json.loads(src.read_text())), indent=2) + "\n"
    )
