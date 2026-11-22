"""Repeat the companion image-only forecast with stronger automatic labels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from analyze import automatic, read


def forecast(source, roma, tracker):
    import compare
    import transfer

    table = read(source, roma, tracker)
    ids = table["ids"]
    box = table["box"]
    events = compare.rows(source / "events.jsonl")
    d = {
        "id": ids,
        "center": box.mean(1)[:, None, :],
        "box": box,
        "verb": np.array([events[key]["verb"] for key in ids]),
        "video": table["video"],
        "fold": table["fold"],
    }
    for name in ("qwen", "molmo"):
        points = compare.rows(source / (name + ".jsonl"))
        d[name] = np.array([points[key]["point"] for key in ids]) * table["scale"]
    kernel, center, size = transfer.kernel(d)
    truth = table["truth"]
    thumb = {name: v[:, 0] for name, v in automatic(table).items()}
    labels = {
        "human": truth[:, 0],
        "grid": thumb["cotracker"],
        "roma": thumb["roma_backward"],
        "alltracker": thumb["alltracker_box_similarity"],
        "three_trackers": thumb["three_trackers"],
        "box_confident": thumb["box_confident"],
    }
    # Keep only fixed, label-free teachers to avoid fitting on evaluation folds.
    values = np.column_stack(
        [np.clip((xy - center) / size, -1, 1) for xy in labels.values()]
    )
    pred = np.empty((transfer.DRAWS, len(ids), len(labels), 2))
    for draw, test, donors in transfer.plans(d):
        coefficients = np.linalg.solve(
            kernel[np.ix_(donors, donors)] + np.eye(len(donors)), values[donors]
        )
        unit = (kernel[np.ix_(test, donors)] @ coefficients).reshape(
            len(test), len(labels), 2
        )
        pred[draw, test] = center[test, None] + unit * size[test, None]
    all_points = {k: pred[:, :, idx] for idx, k in enumerate(labels)}
    all_points["box_center"] = center
    thumb_error = {
        k: np.linalg.norm(v - truth[:, 0], axis=-1) for k, v in all_points.items()
    }
    either_error = {
        k: np.linalg.norm(v[..., None, :] - truth, axis=-1).min(-1)
        for k, v in all_points.items()
    }
    contrasts = [("human", k) for k in all_points if k != "human"]
    out = {
        "thumb": compare.report(d["video"], thumb_error, contrasts),
        "either": compare.report(d["video"], either_error, contrasts),
    }
    expected = json.loads((source / "transfer.json").read_text())
    for target in out:
        for label in ("human", "grid", "box_center"):
            for key, value in expected[target]["scores"][label].items():
                np.testing.assert_allclose(
                    value, out[target]["scores"][label][key], rtol=1e-10
                )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("roma", type=Path)
    parser.add_argument("alltracker", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    print(
        json.dumps(
            forecast(args.source, args.roma, args.alltracker), indent=2, allow_nan=False
        )
    )
