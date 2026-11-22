"""Rebuild trials.csv.gz from Galati et al.'s pinned public archive."""

import argparse
import csv
import gzip
import io
import itertools
import math
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import pyreadr

REV = "7c29b7acc8a8f400ebde502e3ecd42e2419c8f13"
URL = f"https://codeload.github.com/alexiagalati/social-configural-dynamics/zip/{REV}"
DEST = Path(__file__).with_name("trials.csv.gz")


def reference(archive, prefix, arm):
    """Use the authors' included sessions and pre-trimming trial summaries."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ref.Rd"
        path.write_bytes(
            archive.read(f"{prefix}Code/GDD{arm.upper()}_churnedRawTrajectoryData.Rd")
        )
        tables = pyreadr.read_r(str(path))
    ref = defaultdict(dict)
    for table in ("resAll", "resAllError"):
        for row in tables[table].itertuples():
            ref[row.fl][int(row.trial)] = row
    return ref


def trials(raw, corrected):
    data = defaultdict(list)
    identity = set()
    last = 0
    for line in raw.decode(errors="replace").splitlines():
        fields = line.split("\t")
        if len(fields) != 19 or not fields[14].isdigit():
            continue
        schedule, token = fields[:2]
        num = int(fields[14])
        # 886.txt contains a three-trial start followed by a complete
        # session on schedule 4 under a different code.
        if corrected and schedule == "1":
            assert num <= 3
            continue
        identity.add((schedule, token))
        assert num >= last
        last = num
        data[num].append(fields)
    assert len(identity) == 1
    return data


def extract(archive):
    prefix = archive.namelist()[0]
    people = 0
    collisions = defaultdict(set)
    rows = []
    for arm in ("1a", "1b"):
        ref = reference(archive, prefix, arm)
        for src, expected in sorted(ref.items()):
            people += 1
            person = f"p{people:03d}"
            corrected = (arm, src) == ("1b", "886.txt")
            events = trials(archive.read(f"{prefix}Data/Exp{arm}/{src}"), corrected)
            assert set(events) == set(expected) | {1}
            start = int(events[1][0][15])
            previous_end = -1
            for num, moves in events.items():
                first = moves[0]
                pickup = next(
                    i for i, m in enumerate(moves) if m[2] in {"F1init", "F2init"}
                )
                choice = moves[pickup][2][:2]
                first_ms = int(first[15])
                rt = int(moves[pickup][15]) - first_ms
                assert rt >= 0 and first_ms > previous_end
                previous_end = int(moves[pickup][15])
                points = [tuple(map(float, m[-2:])) for m in moves[: pickup + 1]]
                path = sum(math.dist(a, b) for a, b in itertools.pairwise(points))
                seat, layout, cue, speaker = first[10:14]
                conflict = first[3] == "ambig"
                if num > 1 and not (corrected and num <= 3):
                    check = expected[num]
                    assert check.chosen == choice and check.RTDV == rt
                    assert abs(check.totalDistanceDV - path) < 1e-5
                    assert (
                        check.folder_config == layout and check.instruction == cue[:4]
                    )
                    assert (check.other if conflict else check.cor) == speaker
                if cue in ("left", "right"):
                    x1, y1, x2, y2 = map(float, first[6:10])
                    assert x1 < x2
                    delta = {"S": x2 - x1, "N": x1 - x2, "E": y1 - y2, "W": y2 - y1}[
                        seat
                    ]
                    assert delta and ((delta > 0) == (cue == "left")) == (
                        speaker == "F1"
                    )
                    assert conflict == ((speaker == "F1") != (cue == "left"))
                collisions[first[1]].add(person)
                rows.append(
                    {
                        "arm": arm,
                        "file": person,
                        "schedule": first[0],
                        "trial": num,
                        "practice": int(num == 1),
                        "layout": layout,
                        "cd": "",
                        "seat": seat,
                        "cue": cue,
                        "audio": first[4],
                        "conflict": int(conflict),
                        "choice": choice,
                        "speaker": speaker,
                        "rt_ms": rt,
                        "start_ms": first_ms - start,
                        "keep": int(rt < 6000 and path < 1000),
                        "token_collision": first[1],
                    }
                )
    assert people == 188 and len(rows) == 7705
    for row in rows:
        row["token_collision"] = int(len(collisions[row["token_collision"]]) > 1)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="local pinned source zip")
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    source = args.archive
    if source is None:
        with urllib.request.urlopen(URL, timeout=60) as r:
            source = io.BytesIO(r.read())
    with zipfile.ZipFile(source) as z:
        assert z.comment.decode() == REV
        rows = extract(z)
    data = io.StringIO()
    writer = csv.DictWriter(data, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    args.output.write_bytes(gzip.compress(data.getvalue().encode(), mtime=0))


if __name__ == "__main__":
    main()
