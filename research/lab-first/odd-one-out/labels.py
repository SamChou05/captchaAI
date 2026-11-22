"""Prepare anonymous evaluation targets and describe actual response latency."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from levels import Builtins, donors, order, read


def rating_targets():
    respondents = defaultdict(list)
    for r in csv.DictReader(open("pair.csv")):
        if r["exp_trial_type"] != "exp_trial" or not r["response"]:
            continue
        key = tuple(sorted(Path(r[k]).name for k in ("image1Path", "image2Path")))
        respondents[r["prolific_id"]].append((key, float(r["response"])))
    collected = defaultdict(list)
    n = 0
    for trials in respondents.values():
        if max(v for _, v in trials) > 5:
            continue
        n += 1
        for key, value in trials:
            collected[key].append(value)
    assert n == 49 and len(collected) == 200
    keys = sorted(collected)
    return (
        keys,
        [np.mean(collected[k]) for k in keys],
        sum(len(v) for v in collected.values()),
    )


def clskey(names):
    cs = [s[:9] for s in names]
    return (
        next((n for n, c in enumerate(cs) if cs.count(c) == 1), -1)
        if len(set(cs)) == 2
        else -1
    )


def ordered(fs, votes):
    return sorted(votes, key=lambda v: order(v[0] + str(fs)))


def statistics(rows):
    valid = [(v, t, key) for v, t, key in rows if v >= 0]
    ts = [t for v, t, k in valid]
    labeled = [v == k for v, t, k in valid if k >= 0]
    return dict(
        items=len(rows),
        valid=len(valid),
        median_ms=float(np.median(ts)),
        p90_ms=float(np.quantile(ts, 0.9)),
        under_3s=sum(v <= 3000 for v in ts) / len(rows),
        key_accuracy=float(np.mean(labeled)) if labeled else None,
    )


def human(groups):
    with open("processed.pkl", "rb") as f:
        raw = Builtins(f).load()
    stats = defaultdict(list)
    for trials in raw.values():
        if len(trials) > 352:
            continue
        seen = False
        for trial in trials:
            if trial["exp_trial_type"] != "exp_trial":
                continue
            fs = tuple(sorted(trial[f"image{i}Path"] for i in (1, 2, 3)))
            c = trial["selected_image"]
            v = fs.index(c) if c in fs else -1
            record = (v, trial["rt"], clskey(fs))
            ty = trial["triplet_type"]
            stats[ty].append(record)
            if not seen:
                stats["first_" + ty].append(record)
                stats["first_experiment"].append(record)
                if len(trials) == 352:
                    stats["first_complete_session"].append(record)
                    stats["first_complete_" + ty].append(record)
                seen = True
    summary = {k: statistics(v) for k, v in stats.items()}
    keys = defaultdict(list)
    for (ty, fs), v in groups.items():
        if len(set(x[0] for x in v)) != 5 or min(x[1] for x in v) < 0:
            continue
        s = ordered(fs, v)
        votes = [x[1] for x in s]
        keys[ty].append((votes, [x[2] for x in s]))
    for ty, allvotes in keys.items():
        selected = [(v, t) for v, t in allvotes if len(set(v[:3])) == 1]
        next2 = [(v[i], t[i], v[0]) for v, t in selected for i in (3, 4)]
        summary["consensus_" + ty] = dict(
            eligible=len(allvotes),
            discovery_unanimous=len(selected),
            **statistics(next2),
        )
    return summary


def arrays(roster, groups, train):
    choices = []
    allowed = []
    timings = []
    for row in roster:
        fs = tuple(row["files"])
        responses = ordered(fs, groups[row["kind"], fs])
        choices.append([v[1] for v in responses])
        allowed.append([v[0] in train for v in responses])
        timings.append([v[2] for v in responses])
        if row["arm"] == "fast":
            assert not allowed[-1][-1]
        else:
            assert any(allowed[-1]) == (row["arm"] == "train")
    return dict(
        votes=np.array(choices), eligible=np.array(allowed), rt=np.array(timings)
    )


def main():
    data, groups = read()
    train = donors(data)
    roster = json.load(open("roster.json"))
    extra = json.load(open("followup/roster.json"))
    np.savez_compressed("followup/judgments.npz", **arrays(extra, groups, train))
    names, rating, total = rating_targets()
    np.savez_compressed(
        "judgments.npz",
        **arrays(roster, groups, train),
        pairs=np.array(names),
        ratings=np.array(rating),
    )
    summary = human(groups)
    summary["pair_responses"] = total
    Path("human.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
