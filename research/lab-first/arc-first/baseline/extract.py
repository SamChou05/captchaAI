"""Extract anonymous numeric prefixes and audit the public ARC replay mirror."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq

PREFIX = 16
# Source frames are nested lists of numbers followed by another JSON field.
# Strip them before parsing the metadata of long trajectories.
FRAME = re.compile(r'"frame":\s*\[[^"]*\](?=\s*,)')
COLUMNS = [
    "env",
    "game_id",
    "trajectory",
    "won",
    "actions_by_level",
    "levels_completed",
    "resets",
    "total_actions",
]


def official():
    path = Path("official_counts.csv")
    if not path.exists():
        path = Path("../official_counts.csv")
    return {
        row["game"]: (int(row["plays"]), int(row["solves"]))
        for row in csv.DictReader(path.open())
    }


def records(columns=COLUMNS):
    files = json.loads(Path("basefiles.json").read_text())
    demos = official()
    for entry in files:
        path = Path(entry["path"]).name
        with open(path, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == entry["lfs"]["oid"]
        source = pq.ParquetFile(path)
        for batch in source.iter_batches(
            batch_size=1, columns=columns, use_threads=False
        ):
            row = batch.to_pylist()[0]
            assert row["env"] in demos and row["game_id"][:4] == row["env"]
            yield row


def code(raw):
    value = str(raw).removeprefix("ACTION")
    return 0 if value == "RESET" else int(value)


def parse_action(frame):
    move = frame["action_input"]
    a = code(move["id"])
    assert 0 <= a <= 7
    if a == 6:
        d = move["data"]
        assert 0 <= d["x"] <= 63 and 0 <= d["y"] <= 63
        return [a, d["x"], d["y"]]
    return [a]


def extract(r):
    raw = r["trajectory"]
    stripped, n = FRAME.subn('"frame":null', raw)
    events = json.loads(stripped)
    assert n == len(events) > 0
    assert json.JSONDecoder().raw_decode(raw, 1)[0]["data"]["frame"]
    first = events[0]
    assert first["data"]["levels_completed"] == 0
    anchor = code(first["data"]["action_input"]["id"]) == 0
    t0 = datetime.fromisoformat(first["timestamp"])
    steps = events[1:] if anchor else events
    prefix = steps[:PREFIX]
    actions = [parse_action(ev["data"]) for ev in prefix]
    elapsed = [
        (datetime.fromisoformat(ev["timestamp"]) - t0).total_seconds() for ev in prefix
    ]
    times = elapsed if anchor else [None] * len(actions)
    reached = next(
        (j for j, ev in enumerate(steps, 1) if ev["data"]["levels_completed"] >= 1),
        None,
    )
    won = any(ev["data"]["state"] == "WIN" for ev in steps)
    summary = [
        int(v)
        for run in (r["actions_by_level"] or [])
        for level, v in (run or [])
        if level == 1
    ]
    reported = min(summary) if summary else None
    level1_flag_diff = (reached is not None) != (max(r["levels_completed"]) >= 1)
    won_diff = won != bool(r["won"])
    row = dict(
        game=r["env"],
        actions=actions,
        times_s=times,
        level1=dict(actions=reached, completed=reached is not None),
        won=won,
    )
    info = dict(
        plays=1,
        flag_diff=int(level1_flag_diff),
        won_diff=int(won_diff),
        solves=int(won),
        first_level=int(reached is not None),
        l1_by16=int(reached is not None and reached <= PREFIX),
        inputs=len(steps),
        short_prefix=int(len(actions) < PREFIX),
        prefix_resets=sum(x[0] == 0 for x in actions),
        prefix_action7=sum(x[0] == 7 for x in actions),
        nonmonotone=int(any(a > b for a, b in zip([0] + elapsed, elapsed))),
        first_count_diff=int(reached != reported),
        raw_one_more=int(reported is not None and reached == reported + 1),
        total_diff=int(len(steps) != r["total_actions"]),
        total_extra=len(steps) - r["total_actions"],
    )
    interval = (
        median(b - a for a, b in zip(elapsed, elapsed[1:]))
        if len(elapsed) > 1
        else None
    )
    completion = None
    if anchor and reached is not None:
        completion = (
            datetime.fromisoformat(steps[reached - 1]["timestamp"]) - t0
        ).total_seconds()
    return "original" if anchor else "legacy", row, info, interval, completion


def write(path, rows):
    tmp = Path(path + ".tmp")
    with tmp.open("w") as f:
        for row in sorted(rows, key=lambda r: (r["game"], r["actions"], r["times_s"])):
            print(json.dumps(row, separators=(",", ":")), file=f)
    tmp.replace(path)


def main():
    out = defaultdict(list)
    sums = defaultdict(Counter)
    grouped = defaultdict(Counter)
    versions = defaultdict(set)
    gaps = defaultdict(list)
    completed = []
    for r in records():
        cohort, row, info, interval, completion = extract(r)
        if completion is not None:
            completed.append(completion)
        out[cohort].append(row)
        if interval is not None:
            gaps[cohort].append(interval)
        sums[cohort].update(info)
        grouped[r["env"], cohort].update(info)
        versions[r["env"]].add(r["game_id"])
    assert (len(out["original"]), len(out["legacy"])) == (317, 23)
    for cohort, rows in out.items():
        write(cohort + ".jsonl", rows)
    timing = {}
    for depth in (1, 3, 8, 16):
        seconds = [
            r["times_s"][depth - 1]
            for r in out["original"]
            if len(r["times_s"]) >= depth
        ]
        timing[depth] = dict(
            n=len(seconds),
            median_s=median(seconds),
            under_3s=sum(t <= 3 for t in seconds),
        )
    audit = dict(
        counts=dict(sums),
        elapsed=timing,
        median_of_median_input_spacing_s={k: median(v) for k, v in gaps.items()},
    )
    audit["completion_s"] = dict(
        n=len(completed),
        median=median(completed),
        fastest=min(completed),
        under_3s=sum(x <= 3 for x in completed),
    )
    Path("audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    table = []
    for game, (n, wins) in sorted(official().items()):
        primary, legacy = grouped[game, "original"], grouped[game, "legacy"]
        total = primary + legacy
        assert len(versions[game]) == 1
        table.append(
            dict(
                game=game,
                game_build=next(iter(versions[game])),
                official_n=n,
                official_wins=wins,
                mirror_n=total["plays"],
                mirror_wins=total["solves"],
                anchored_n=primary["plays"],
                anchored_wins=primary["solves"],
                anchored_level1=primary["first_level"],
                unanchored_n=legacy["plays"],
                unanchored_wins=legacy["solves"],
                unanchored_level1=legacy["first_level"],
                l1_count_discrepancies=total["first_count_diff"],
                total_count_discrepancies=total["total_diff"],
            )
        )
    with open("counts.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
