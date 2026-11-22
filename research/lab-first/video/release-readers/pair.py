"""Add blinded clip rankings to the same-pair, held-out-prompt analysis."""

import csv
import gzip
import json
import sys
from contextlib import chdir
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
from compare import compare, data


def rankings():
    with (HERE / "rankings.csv").open() as f:
        rows = list(csv.DictReader(f))
    scores = {(r["arm"], r["scene"], r["clip"]): float(r["rank"]) for r in rows}
    assert len(scores) == len(rows) == 600
    return scores


def analysis(direct, old_panels, scores):
    with chdir(PARENT):
        d = data(direct)
    with gzip.open(PARENT / "scores.csv.gz", "rt") as f:
        rows = [r for r in csv.DictReader(f) if not direct or r["direct"]]
    assert np.array_equal(d["n"], [int(r["n"]) for r in rows])
    assert np.array_equal(d["a"], [int(r["wins1"]) for r in rows])
    assert np.array_equal(d["prompt"], [r["prompt_group"] for r in rows])

    # Lower rank means higher visual integrity. A positive contrast favors clip1.
    features = {}
    raw = {}
    for arm in ("full", "short"):
        margin = np.array(
            [
                scores[arm, r["scene"], r["clip2"]]
                - scores[arm, r["scene"], r["clip1"]]
                for r in rows
            ]
        )
        features[arm] = margin
        raw[arm] = {
            "agreement": float(np.mean(0.5 + np.sign(margin) * (d["y"] - 0.5))),
            "majority": float(
                np.mean(0.5 + 0.5 * np.sign(margin) * np.sign(d["y"] - 0.5))
            ),
            "ties": int((margin == 0).sum()),
        }

    panels = {}
    for name, extra in [
        ("previous", []),
        ("plus_full", [features["full"]]),
        ("plus_short", [features["short"]]),
        ("plus_both", list(features.values())),
    ]:
        extended = dict(d, x=np.column_stack([d["x"], *extra]))
        panels[name] = {}
        for k in (1, 3, 5):
            result = compare(extended, k)
            if name == "previous":
                for metric in ("agreement", "majority", "brier"):
                    assert np.allclose(
                        result[f"{metric}_difference"],
                        old_panels[str(k)][f"{metric}_difference"],
                        atol=1e-10,
                    )
            panels[name][k] = result
    return {
        "pairs": len(rows),
        "votes": int(d["n"].sum()),
        "raw": raw,
        "panels": panels,
    }


if __name__ == "__main__":
    old = json.loads((PARENT / "results.json").read_text())
    scores = rankings()
    out = {
        key: analysis(direct, old[key]["panels"], scores)
        for direct, key in ((False, "all"), (True, "disjoint_direct"))
    }
    (HERE / "pair-results.json").write_text(json.dumps(out, indent=2) + "\n")
