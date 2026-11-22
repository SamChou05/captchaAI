"""Re-evaluate the motor proxy with the sibling study's stronger temporal forecasts."""

import json
import sys

import numpy as np

from estimate import broadcast, intervals, stats, summary
from project import ROOT, STRONG, data, devices, layout, tap_samples
from select_dot import gather, nearest


def all_predictions(d):
    sys.path.insert(0, str(STRONG))
    import analyze

    table = analyze.read(
        ROOT.parent, STRONG / "roma.jsonl", STRONG / "alltracker.jsonl"
    )
    idx = {k: i for i, k in enumerate(table["ids"])}
    ids = [idx[k] for k in d["id"]]
    np.testing.assert_array_equal(table["truth"][ids], d["y"])
    return {k: v[ids] for k, v in analyze.automatic(table).items()}


def selected(d, pred, tol):
    distance = np.linalg.norm(pred - d["y"][:, None, 1], axis=-1)
    choices = np.zeros(len(pred), int)
    keys = []
    for f in range(5):
        fit = d["fold"] != f
        rates = np.mean(distance[fit] <= tol, axis=0)
        best = int(np.lexsort((distance[fit].mean(0), -rates))[0])
        choices[~fit] = best
        keys.append(best)
    return gather(pred, choices), keys


def run():
    d = data()
    phones = devices()
    pool = all_predictions(d)
    names = list(pool)
    target = d["y"][:, 1]
    full = np.stack(list(pool.values()), axis=1)
    all_index = full[:, :, 1]
    basic = [
        "roma_backward",
        "roma_box_similarity",
        "cotracker",
        "alltracker_box_similarity",
    ]
    cand = np.stack([pool[k] for k in basic], axis=1)
    thumb = cand[:, :, 0]
    index = cand[:, :, 1]
    values = {"direct": summary(broadcast(d["baseline"] - target))}
    counts = {
        k: [
            int(np.sum(np.linalg.norm(v[:, 1] - target, axis=-1) <= t))
            for t in (0.01, 0.05)
        ]
        for k, v in pool.items()
    }
    for name, pts in [("oracle_four", index), ("oracle_full", all_index)]:
        idx = np.linalg.norm(pts - target[:, None], axis=-1).argmin(axis=1)
        values[name] = summary(broadcast(gather(pts, idx) - target))
    base, fine = selected(d, all_index, 0.01)
    coarse, names5 = selected(d, all_index, 0.05)
    values["auto"] = summary(broadcast(base - target))
    values["auto5"] = summary(broadcast(coarse - target))
    direct = np.linalg.norm(thumb - d["y"][:, 0, None], axis=-1).argmin(axis=1)
    values["exact_thumb"] = summary(broadcast(gather(index, direct) - target))
    disagreement = np.linalg.norm(d["baseline"] - d["object"][:, 1], axis=1)
    top = np.zeros(len(target), bool)
    top[np.argsort(-disagreement, kind="stable")[:31]] = True
    coverage = {}
    for view in ("box4", "track4", "track8"):
        touch, inside, _ = tap_samples(d, phones, view)
        lo, size, _ = layout(d, view)
        covered = ((d["y"][:, 0] >= lo) & (d["y"][:, 0] <= lo + size)).all(-1)
        coverage[view] = {
            "top_outside": int(np.sum(top & ~covered)),
            "top_visible_covered": int(np.sum(top & covered & d["visible"][:, 0])),
        }
        inview = ((thumb >= lo[:, None]) & (thumb <= lo[:, None] + size[:, None])).all(
            -1
        )
        choice = nearest(touch, inside, thumb, inview)
        pick = gather(index, choice)
        pred = np.where(
            (inside & inview.any(-1)[:, None, None, None])[..., None],
            pick,
            broadcast(base),
        )
        values["nearest_" + view] = summary(pred - broadcast(target))
        estimate = np.where(
            inside[..., None], touch + broadcast(d["shift"]), broadcast(base)
        )
        metrics = summary(estimate - broadcast(target))
        values["shift_" + view] = metrics
        values["top_" + view] = np.where(
            top[:, None, None, None], metrics, values["auto"]
        )
        visible = top & d["visible"][:, 0]
        values["visible_" + view] = np.where(
            visible[:, None, None, None], metrics, values["auto"]
        )
        # Count all targeted out-of-crop thumb locations as misses, even if
        # the automatic fallback would have succeeded.
        lose = top & ~covered
        vals = values["top_" + view][..., :2].copy()
        vals[lose] = 0
        coverage[view]["pessimistic_top"] = vals.mean((0, 1, 2)).tolist()
    comparisons = [(k, "auto") for k in values if k != "auto"] + [
        (k, "auto5")
        for k in ("nearest_box4", "shift_box4", "top_box4", "top_track4", "top_track8")
    ]
    comparisons.extend(
        [
            (k, "direct")
            for k in [
                "oracle_full",
                "oracle_four",
                "nearest_box4",
                "nearest_track4",
                "top_track4",
                "top_track8",
            ]
        ]
    )
    return {
        "all_pool_counts": counts,
        "four_candidates": basic,
        "all_candidates": names,
        "chosen_at_01": [names[j] for j in fine],
        "chosen_at_05": [names[j] for j in names5],
        "rates": {k: stats(v) for k, v in values.items()},
        "difference": intervals(d["video"], values, comparisons),
        "coverage": coverage,
    }


if __name__ == "__main__":
    r = run()
    path = ROOT / "expanded.json"
    if "--check" in sys.argv:
        assert r == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(r, indent=2) + "\n")
    print(r["chosen_at_01"])
    print({k: round(v["pck01"], 4) for k, v in r["rates"].items()})
