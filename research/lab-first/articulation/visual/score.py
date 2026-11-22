"""Score frozen source-index decisions against Artiverse and historical priors."""

import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from map_answers import check_freeze


def read(path):
    return json.loads(Path(path).read_text())


def write(path, v):
    Path(path).write_text(json.dumps(v, indent=2) + "\n")


def references():
    replica = Path(os.environ.get("REPLICA", "../replica"))
    old = Path(os.environ.get("EARLIER", "/private/tmp/lab-first/articulation"))
    now = read(replica / "assets.json")
    prev = read(old / "assets.json")
    assert len(now) == 128 and len(prev) == 96
    assert not {x["key"] for x in now} & {x["key"] for x in prev}
    sample = read("sample.json")
    rows = {x["id"]: x for x in read(replica / ".work/hinges.json")}
    targets = {}
    for r in sample:
        y = rows[r["source"]]
        assert all(
            y[k] == r[k] for k in ("pid", "asset", "cause", "poses", "outward", "pred")
        )
        names = ["key", "candidate_valid", "reference_error", "range_valid"]
        targets[r["source"]] = {k: y[k] for k in names}
    # Historical comparison only needs centred doors, including all defaults.
    legacy = []
    for r in read(old / ".work/hinges.json"):
        if abs(r["outer_offset"]) > 0.03:
            continue
        legacy.append(
            dict(
                id=r["id"],
                asset=r["asset"],
                category=r["category"],
                default=r["cause"] == "default",
                right=r["poses"][r["key"]]["rotation"] > 0,
            )
        )
    return dict(targets=targets, legacy=legacy)


def prior(legacy, pooled=False, centered=False):
    rows = [r for r in legacy if r["default"] or centered]
    total = Counter(x["category"] for x in rows)
    positives = Counter(x["category"] for x in rows if x["right"])
    rate = (1 + sum(positives.values())) / (2 + len(rows))

    def p1(row):
        if row["cause"] != "default":
            return float(row["pred"])
        category = row["object_key"].split("/")[0]
        q = rate if pooled else (positives[category] + 4 * rate) / (total[category] + 4)
        return q if row["poses"][1]["rotation"] > 0 else 1 - q

    stats = dict(
        n=len(rows),
        objects=len(set(x["asset"] for x in rows)),
        right=sum(positives.values()),
        by_category=total,
        right_by_category=positives,
    )
    return p1, stats


def records():
    d = read("references.json")
    key = d["targets"]
    sample = read("sample.json")
    with open("predictions.csv") as f:
        preds = {r["id"]: r for r in csv.DictReader(f)}
    fs = {}
    stats = {}
    for name, opts in [
        ("historic", {}),
        ("pooled", dict(pooled=True)),
        ("centered", dict(centered=True)),
    ]:
        fs[name], stats[name] = prior(d["legacy"], **opts)
    rows = []
    for s in sample:
        pid = s["source"]
        y = key[pid]
        pred = preds[pid]
        default = s["cause"] == "default"
        options = {"geometry": (s["pred"], float(s["pred"]))}
        for k, f in fs.items():
            p = f(s)
            options[k] = (int(p > 0.5), p)
        cues = {}
        for r in ("flat", "texture"):
            cue = bool(int(pred[r + "_cue"]))
            cues[r] = cue
            pick = int(pred[r + "_pose"])
            p = int(pred[r + "_p1"]) / 100
            options[r] = (pick, p)
            for fallback in ("geometry", "historic", "pooled", "centered"):
                options[fallback + "_" + r + "_cue"] = (
                    (pick, p) if default and cue else options[fallback]
                )
        rows.append(
            dict(
                id=pid,
                asset=s["asset"],
                category=s["object_key"].split("/")[0],
                default=default,
                gold=y["key"],
                valid=y["candidate_valid"],
                options=options,
                cues=cues,
            )
        )
    return rows, stats


def metrics(rows, contrast=True):
    labels = np.array([r["gold"] for r in rows])
    ok = np.array([r["valid"] for r in rows])
    unique, idx = np.unique([r["asset"] for r in rows], return_inverse=True)
    n = len(unique)
    correct = {}
    loss = {}
    out = dict(doors=len(rows), objects=n, valid=int(ok.sum()), methods={})
    for name in rows[0]["options"]:
        if not contrast and name not in [
            "geometry",
            "historic",
            "pooled",
            "centered",
            "flat",
            "texture",
        ]:
            continue
        pose, p = np.array([r["options"][name] for r in rows]).T
        acc = correct[name] = (pose == labels).astype(float)
        b = loss[name] = (p - labels) ** 2
        out["methods"][name] = dict(
            pivot_hits=int(acc.sum()),
            motion_hits=int(acc[ok].sum()),
            brier=float(b.mean()),
            tied=int((p == 0.5).sum()),
            tie_adjusted_hits=float(np.where(p == 0.5, 0.5, acc).sum()),
            equal_object_accuracy=float(
                np.mean(np.bincount(idx, weights=acc) / np.bincount(idx))
            ),
        )
    if not contrast:
        return out
    # Resample source objects with all of their doors. Estimate accuracy per door.
    rng = np.random.default_rng(271834)
    weights = rng.multinomial(n, np.ones(n) / n, size=40000)[:, idx]
    denom = weights.sum(1)

    def est(v):
        z = (weights @ v) / denom
        return np.r_[v.mean(), np.quantile(z, [0.025, 0.975])].round(8).tolist()

    tests = [("texture", "flat")]
    for r in ("flat", "texture"):
        for m in ("geometry", "historic", "pooled", "centered"):
            tests.extend([(r, m), (m + "_" + r + "_cue", m)])
    comp = {}
    for x, y in tests:
        delta = correct[x] - correct[y]
        comp[x + " vs " + y] = dict(
            accuracy_gain=est(delta),
            brier_reduction=est(loss[y] - loss[x]),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
        )
    out["contrasts"] = comp
    return out


def main():
    check_freeze()
    digest, _ = Path("PREDICTIONS.sha256").read_text().split()
    assert hashlib.sha256(Path("predictions.csv").read_bytes()).hexdigest() == digest
    if "--export" in sys.argv:
        write("references.json", references())
    rows, priors = records()
    defaults = [r for r in rows if r["default"]]
    controls = [r for r in rows if not r["default"]]
    result = dict(
        priors=priors,
        default=metrics(defaults),
        controls=metrics(controls),
        combined=metrics(rows, False),
        groups={},
    )
    groups = result["groups"]
    # Post-unsealing shortcut check. Retain the category but replace the
    # cue-bearing item's probability by a forecast on a random item from its
    # category. Integrate over every possible assignment within category.
    hybrid = "centered_texture_cue"
    errors = []
    for item in defaults:
        peers = [r for r in defaults if r["category"] == item["category"]]
        errors.append(
            np.mean([(p["options"][hybrid][1] - item["gold"]) ** 2 for p in peers])
        )
    result["permuted_within_category_brier"] = float(np.mean(errors))
    for tag in ("flat", "texture"):
        for val in (False, True):
            groups[f"{tag}_cue_{int(val)}"] = metrics(
                [r for r in defaults if r["cues"][tag] == val], False
            )
    for c in sorted({r["category"] for r in defaults}):
        groups[c] = metrics([r for r in defaults if r["category"] == c], False)
    write("scores.json", result)


if __name__ == "__main__":
    main()
