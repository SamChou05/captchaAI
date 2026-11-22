"""Calibrate within independent panels and preserve paired selection results."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_target import data, fit, observations


def emit(rows):
    flat = []
    for r in rows:
        for i, person in enumerate(r["target"]):
            row = {
                k: r[k]
                for k in (
                    "id",
                    "rich",
                    "visitor",
                    "high_cal",
                    "high_nonempty",
                    "multiple",
                    "changed_region",
                )
            }
            row.update(
                target=person,
                nonblank=r["nonblank"][i],
                weight=r["weight"] / len(r["target"]),
            )
            row.update({k: int(v[i]) for k, v in r["hits"].items()})
            flat.append(row)
    return {k: np.array([r[k] for r in flat]) for k in flat[0]}


if __name__ == "__main__":
    marks, info = data(Path(sys.argv[1]))
    cfg = fit(marks, info)
    Path("fitted.json").write_text(json.dumps(cfg, indent=2) + "\n")
    np.savez_compressed("outcomes.npz", **emit(observations(marks, info, cfg)))
