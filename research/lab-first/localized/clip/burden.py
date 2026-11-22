"""Summary of source protocol timing, computed from the public NYU logs."""

from pathlib import Path
from datetime import datetime
from collections import defaultdict
import json
from statistics import median

ROOT = Path(__file__).resolve().parent
files = {r["source"] for r in map(json.loads, open(ROOT / "data/manifest.jsonl"))}
records = json.load(open(ROOT / ".work/geneva.json"))
users = defaultdict(list)
single = ending = 0
for r in records:
    vid = r["videoID"].strip('"')
    if r.get("timestamp"):
        t = datetime.fromisoformat(r["timestamp"]).timestamp()
        users[r["userID"]].append((t, vid))
    if vid.startswith("vc2/"):
        manual = [
            box
            for box in json.loads(r.get("annotation") or "[]")
            if not box.get("interpolated")
        ]
        if len(manual) == 1 and len(json.loads(r.get("labels") or "[]")) == 1:
            single += 1
            ending += manual[0]["time"] == 1.6
intervals = defaultdict(list)
for rs in users.values():
    rs.sort()
    for (t0, _), (t, vid) in zip(rs, rs[1:]):
        if vid in files:
            intervals[vid.split("/")[0]].append(t - t0)
summary = dict(
    same_single=single,
    same_single_end=ending,
    intersubmission={
        g: dict(n=len(a), median_s=median(a)) for g, a in intervals.items()
    },
)
(ROOT / "results/burden.json").write_text(json.dumps(summary, indent=2) + "\n")
