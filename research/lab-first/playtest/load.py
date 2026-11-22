"""Reconstruct the original board, first click, full first gesture and trial outcomes."""

import json
from collections import Counter
from os import environ
from pathlib import Path

import pandas as pd

root = Path(environ["RUSH_DATA"])


def accepted(g):
    times = g.t[g.t >= g.t.iloc[0]]
    return (
        (times.iloc[-1] - times.iloc[0] >= 3600000 or g.instance.nunique() == 70)
        and (g.event == "win").any()
        and times.is_monotonic_increasing
    )


def rush():
    d = pd.read_csv(root / "all_subjects.csv")
    names = {file.stem for file in (root / "problems").glob("*.json")}
    workers = sorted({v.split(":")[0] for v in d.subject.unique()})
    rows = []
    rejects = Counter()
    for uid, (person, sub) in enumerate(d.groupby("subject")):
        worker = workers.index(person.split(":")[0])
        passed = bool(accepted(sub))
        items = sub[
            (sub.instance.isin(names))
            & (
                sub.event.isin(
                    ["start", "restart", "drag_start", "drag_end", "surrender", "win"]
                )
            )
        ].drop_duplicates()
        for num, (index, g) in enumerate(items.groupby("instance", sort=False)):
            if g.iloc[0].event != "start":
                rejects[(passed, "no start")] += 1
                continue
            start = g.t.iloc[0]
            rx = []
            initial_tap = None
            first_drag = None
            taken = None
            won = False
            timed = None
            assisted = False
            end_reason = "leave"
            for r in g.iloc[1:].itertuples():
                t = int(r.t - start)
                if r.event in ("start", "restart", "surrender") and not assisted:
                    if not rx and t < 120:
                        continue
                    assisted = True
                    end_reason = r.event
                if r.event == "win":
                    won = True
                    timed = t
                    if not assisted:
                        end_reason = "win"
                    break
                if assisted:
                    continue
                if r.event == "drag_start":
                    taken = (r.piece, r.target, t)
                    if not initial_tap:
                        initial_tap = taken
                if r.event == "drag_end":
                    if not taken:
                        continue
                    if taken[0] != r.piece:
                        rejects[(passed, "mismatch")] += 1
                        continue
                    record = [
                        int(v) for v in (taken[0], taken[1], r.target, taken[2], t)
                    ]
                    if not first_drag:
                        first_drag = record
                    if taken[1] != r.target:
                        rx.append(record)
                    taken = None
            rows.append(
                dict(
                    user=uid,
                    worker=worker,
                    start_ms=int(start),
                    valid=passed,
                    id=index,
                    order=num,
                    won=won,
                    first_win=end_reason == "win",
                    end=end_reason,
                    ms_to_win=timed,
                    raw=first_drag,
                    first_tap=initial_tap,
                    move=rx,
                )
            )
    selected = [v for v in rows if v["valid"]]
    print(
        "rush rows",
        len(rows),
        "quality filtered",
        len(selected),
        len(set(v["user"] for v in selected)),
        sum(v["won"] for v in selected),
        "fail",
        rejects,
    )
    with open("rush.jsonl", "w") as dst:
        for v in rows:
            print(json.dumps(v), file=dst)


if __name__ == "__main__":
    rush()
