"""Post-hoc selective review and higher zoom after the main projection."""

import json
import sys

import numpy as np

from estimate import broadcast, intervals, stats, summary
from project import ROOT, data, devices, layout, project


def results():
    d = data()
    devices_ = devices()
    truth = broadcast(d["y"][:, 1])
    base = broadcast(d["baseline"])
    grid = broadcast(d["object"][:, 1])
    delta = np.linalg.norm(d["baseline"] - d["object"][:, 1], axis=1)
    choose = np.zeros(len(delta), dtype=bool)
    choose[np.argsort(-delta, kind="stable")[:31]] = True
    high = choose[:, None, None, None, None]
    values = {
        "roma": summary(base - truth),
        "alternate": summary(np.where(high, grid, base) - truth),
    }
    metadata = {}
    for tag in ["full", "box4", "track4", "track8"]:
        pred, details = project(d, devices_, tag)
        off = pred - truth
        metadata[tag] = details
        values[tag] = summary(off)
        values["top_" + tag] = summary(np.where(high, pred, base) - truth)
        vis = high & d["visible"][:, 0, None, None, None, None]
        values["visible_" + tag] = summary(np.where(vis, pred, base) - truth)
        a, s, _ = layout(d, tag)
        shown = ((d["y"][:, 0] >= a) & (d["y"][:, 0] <= a + s)).all(-1)
        v = values["top_" + tag][..., :2].copy()
        v[choose & ~shown] = 0
        details["top_excluded"] = int(np.sum(choose & ~shown))
        details["pessimistic_top"] = v.mean((0, 1, 2)).tolist()
        touch = pred - broadcast(d["shift"])
        dist_a = np.linalg.norm(touch - broadcast(d["object"][:, 0]), axis=-1)
        dist_b = np.linalg.norm(touch - broadcast(d["roma"][:, 0]), axis=-1)
        switch = (dist_a < dist_b) & np.any(pred != base, axis=-1)
        values["snap_" + tag] = summary(np.where(switch[..., None], grid, base) - truth)
    # If the correct point is outside the patch, it can be impossible to correct.
    a, s, _ = layout(d, "track8")
    alive = ((d["y"][:, 0] >= a) & (d["y"][:, 0] <= a + s)).all(-1)
    worst = values["track8"][..., :2].copy()
    worst[~alive] = 0
    contrast = [(k, "roma") for k in values if k != "roma"]
    contrast.extend([("top_box4", "alternate"), ("top_track8", "alternate")])
    return {
        "labels": 31,
        "result": {k: stats(v) for k, v in values.items()},
        "comparisons": intervals(d["video"], values, contrast),
        "layouts": metadata,
        "track8_misses_if_off_crop": worst.mean((0, 1, 2)).tolist(),
        "top_visible": int(sum(choose & d["visible"][:, 0])),
    }


if __name__ == "__main__":
    r = results()
    p = ROOT / "diagnostic.json"
    if "--check" in sys.argv:
        assert r == json.loads(p.read_text())
    else:
        p.write_text(json.dumps(r, indent=2) + "\n")
    print({k: round(v["pck01"], 4) for k, v in r["result"].items()})
