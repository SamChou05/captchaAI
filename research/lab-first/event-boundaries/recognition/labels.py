"""Summarize first timestamps and event detector scores on the action-recognition windows."""

import json
import sys
from pathlib import Path

import numpy as np


def read(folder, name, ids):
    result = {}
    with (folder / (name + ".jsonl")).open() as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in ids:
                result[row["id"]] = row
    return result


def first_marks(people, lower):
    return np.array(
        [
            min([t - lower for t in events if lower <= t <= lower + 4], default=np.inf)
            for events in people
        ]
    )


def peak(times, scores, centers):
    # Nearest eligible center to each model timestamp. Preserve peak votes.
    t = np.array(times)
    scores = np.array(scores)
    out = []
    ix = np.argmin(abs(centers[:, None] - t), axis=0)
    for i, v in enumerate(centers):
        keep = (ix == i) & (t >= centers[0]) & (t <= centers[-1])
        out.append(scores[keep].max() if keep.any() else np.interp(v, t, scores))
    return np.array(out)


def pack(path):
    names = set(json.loads((path / "available.json").read_text()))
    rows = read(path, "clips", names)
    csn = read(path, "efficient", names)
    diff = read(path, "diffgebd", names)
    grid = dict(np.load("models/grid.npz"))
    result = []
    for i, uid in enumerate(grid["ids"]):
        if uid not in names or rows[uid]["duration"] < 4:
            continue
        a = rows[uid]
        v = csn[uid]
        b = diff[uid]
        assert v["frame_count_match"] and grid["decoded_frames"][i] == a["num_frames"]
        start = a["duration"] / 2 - 2
        raw = [
            [
                item["start_time"]
                for item in person
                if item["label"].endswith(": Change of Action")
                and item["start_time"] == item["end_time"]
            ]
            for person in a["raw"]
        ]
        centers = grid["times"][i]
        action = first_marks(raw, start)
        generic = first_marks(a["boundaries"], start)
        assert len(action) == len(generic)
        result.append(
            {
                "ids": uid,
                "category": a["category"],
                "centers": centers - start,
                "action": np.pad(action, (0, 5 - len(action)), constant_values=np.nan),
                "generic": np.pad(
                    generic, (0, 5 - len(generic)), constant_values=np.nan
                ),
                "ddm": peak(a["ddm_times"], a["ddm_scores"], centers),
                "csn": peak(v["times"], v["scores"], centers),
                "diff": peak(b["times"], b["scores"], centers),
            }
        )
    return {k: np.stack([row[k] for row in result]) for k in result[0]}


def summary(d):
    rows = {}
    for key in ["action", "generic"]:
        v = d[key]
        n = (~np.isnan(v)).sum(axis=1)
        hits = {str(k): np.mean((v <= k).sum(axis=1) / n) for k in [1, 2, 3, 4]}
        rows[key] = {
            "clips": len(v),
            "raters_per_clip": float(n.mean()),
            "coverage": hits,
        }
    return rows


if __name__ == "__main__":
    data = pack(Path(sys.argv[1]))
    print(json.dumps(summary(data), indent=2))
    np.savez_compressed("labels.npz", **data)
