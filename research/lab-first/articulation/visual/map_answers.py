"""Convert frozen display judgments to source pose indices without reading outcomes."""

import csv
import hashlib
import json
from pathlib import Path


def check_freeze():
    for line in Path("FROZEN.sha256").read_text().splitlines():
        digest, name = line.split()
        assert digest == hashlib.sha256(Path(name).read_bytes()).hexdigest(), name


def read(mode):
    prefix = "V" if mode == "flat" else "T"
    out = {}
    with open(mode + ".csv") as f:
        for i, (uid, which, percent, cue, kind) in enumerate(csv.reader(f), 1):
            p = int(percent)
            assert uid == f"{prefix}{i:03d}"
            assert which in ("A", "B") and 0 <= p <= 100
            assert p == 50 or (p > 50) == (which == "A")
            assert int(cue) == int(kind != "none")
            out[uid] = (which, p, int(cue), kind)
    assert len(out) == 40
    return out


def main():
    check_freeze()
    sample = json.loads(Path("sample.json").read_text())
    modes = ["flat", "texture"]
    votes = {m: read(m) for m in modes}
    rows = []
    for record in sample:
        row = dict(
            id=record["source"],
            asset=record["asset"],
            pid=record["pid"],
            cause=record["cause"],
        )
        for mode in modes:
            uid = record[mode]["id"]
            a = record[mode]["a_pose"]
            assert a in (0, 1)
            choice, confidence, cue, kind = votes[mode].pop(uid)
            pose = a if choice == "A" else 1 - a
            p1 = confidence if a == 1 else 100 - confidence
            row.update(
                {
                    mode + "_id": uid,
                    mode + "_pose": pose,
                    mode + "_p1": p1,
                    mode + "_cue": cue,
                    mode + "_reason": kind,
                }
            )
        rows.append(row)
    assert len(rows) == 40 and all(not v for v in votes.values())
    with open("predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
