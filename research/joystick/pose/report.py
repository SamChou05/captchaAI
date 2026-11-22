"""Score the compact pose evidence, including both archived reader panels."""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "readers"))
from score import ARCHIVE, SIDES, SIGN, top_credit


def records(path):
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def interval(x, ids):
    """Paired percentile bootstrap, sampling complete scene families or matched blocks."""
    units, ix = np.unique(ids, return_inverse=True)
    num = np.bincount(ix, weights=x)
    den = np.bincount(ix)
    samples = np.random.default_rng(4301).integers(len(units), size=(10000, len(units)))
    draws = num[samples].sum(axis=1) / den[samples].sum(axis=1)
    return [float(x.mean()), *np.percentile(draws, [2.5, 97.5]).tolist()]


def rank(margins, rows, groups, comparisons):
    truth = np.array([SIGN[r["preference"]] for r in rows])
    keep = truth != 0
    groups = np.array(groups)[keep]
    results = {}
    credit = {}
    for name, score in margins.items():
        relative = np.sign(score)
        credit[name] = (1 + relative[keep] * truth[keep]) / 2
        results[name] = {
            "decisive_credit": float(credit[name].sum()),
            "decisive_ci": interval(credit[name], groups),
            "strict3": int(((relative * (abs(score) > 0.01)) == truth).sum()),
        }
    deltas = {
        f"{a}_minus_{b}": interval(credit[a] - credit[b], groups)
        for a, b in comparisons
    }
    return {
        "pairs": len(rows),
        "decisive_pairs": int(keep.sum()),
        "methods": results,
        "differences": deltas,
    }


def full(rows):
    scores = {}
    exact = {}
    for name in ["small", "large", "flow"]:
        scores[name] = np.array(
            [[r[f"{name}_{side}"] for side in SIDES] for r in rows], dtype=np.float32
        )
        hits = np.array(
            [[int(r[f"{name}_hits_{side}"]) for side in SIDES] for r in rows]
        )
        exact[name] = hits.mean() / 23
        scores[name + "_hard"] = hits / 23
    scores["blend"] = (scores["large"] + scores["flow"]) / 2
    scores["geometry"] = (
        np.array([[int(r[f"geometry_hits_{side}"]) for side in SIDES] for r in rows])
        / 23
    )
    margins = {k: v[:, 0] - v[:, 1] for k, v in scores.items()}
    groups = [r["group_id"] for r in rows]
    out = rank(margins, rows, groups, [("large", "flow"), ("blend", "flow")])
    out["command_recovery"] = exact
    return out


def windows(pairs, items):
    readers = [json.loads(l) for l in ARCHIVE.read_text().splitlines()]
    reference = {(r["pair_id"], r["side"], r["start"]): r for r in readers}
    pids = {r["pair_id"]: r["block"] for r in readers}
    pools = {"balanced": {}, "matched": {}, "other": {}}
    seen = set()
    for row in items:
        pid, side, start = row["pair_id"], row["side"], int(row["start"])
        key = pid, side, start
        assert key not in seen
        seen.add(key)
        observer = reference.get(key)
        request = row["command"]
        preds = {"pose": (float(row["requested_p"]), row["predicted"] == request)}
        if observer is None:
            assert pid not in pids
            cohort = "other"
            window = "start" if start == 0 else "late"
        else:
            weights = observer["weights"]
            preds["codex"] = (
                weights.get(request, 0) / 100,
                top_credit(weights, request),
            )
            cohort = "balanced" if observer["cohort"] == "balanced" else "matched"
            window = "start" if start == 0 else observer["cohort"]
        pools[cohort].setdefault(pid, {})[window, side] = preds
    assert seen.issuperset(reference)
    assert [len(c) for c in pools.values()] == [64, 54, 331]
    reports = {}
    for cohort, clips in pools.items():
        ids = sorted(clips)
        group = [
            pids[pid] if cohort == "matched" else pairs[pid]["group_id"] for pid in ids
        ]
        periods = [w for w, s in clips[ids[0]] if s == "left"]
        accuracy = {}
        margins = {}
        comps = []
        for model in clips[ids[0]]["start", "left"]:
            delta = []
            for window in periods:
                key = model + "_" + window
                arr = np.array(
                    [[clips[pid][window, side][model] for side in SIDES] for pid in ids]
                )
                margins[key] = arr[:, 0, 0] - arr[:, 1, 0]
                delta.append(margins[key])
                accuracy[key] = arr[:, :, 1].mean(1)
            if cohort == "matched":
                margins[model + "_mean"] = np.mean(delta, axis=0)
                if model == "codex":
                    margins[model + "_mean"] = np.round(margins[model + "_mean"], 10)
        if "pose_late" in margins:
            comps.append(("pose_late", "pose_start"))
        if cohort != "other":
            comps.extend(
                (k, k.replace("pose", "codex")) for k in margins if k.startswith("pose")
            )
            accuracy["start_pose_minus_codex"] = (
                accuracy["pose_start"] - accuracy["codex_start"]
            )
        out = rank(margins, [pairs[p] for p in ids], group, comps)
        out["command_recovery"] = {k: interval(v, group) for k, v in accuracy.items()}
        reports[cohort] = out
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=HERE)
    folder = ap.parse_args().folder
    rows = records(folder / "pairs.csv.gz")
    lookup = {r["pair_id"]: r for r in rows}
    assert len(rows) == len(lookup) == 760
    out = {}
    for split in ["dev", "test"]:
        out[split] = full([r for r in rows if r["split"] == split])
    out["all"] = full(rows)
    out["windows"] = windows(lookup, records(folder / "windows.csv.gz"))
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
