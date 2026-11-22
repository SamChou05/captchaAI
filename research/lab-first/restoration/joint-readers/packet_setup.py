"""Create or audit three blind packets and decode a single favorite per panel."""

import argparse
import csv
import hashlib
import itertools
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("JOINT_WORK", "/private/tmp/lab-first/joint-observers"))
CANDIDATES = "ABCD"
PANEL_RGB_SHA = "74842c61841e2cccceff4c29c4340adc1834a87395cc7bd1a7f2edbe858e48ae"
POSITIONS = [(0, 256), (512, 0), (1024, 0), (512, 512), (1024, 512)]
QUESTION = (
    "Tap the restoration that looks most natural and stays true to the blurry original."
)
INSTRUCTIONS = (
    QUESTION
    + """

The blurry original is on the left. The four restorations form a square to its right. A is upper left, B upper right, C lower left, D lower right. Choose your single favorite A, B, C or D on each panel. If very close, make your best choice.

Read each whole PNG with view_image in numeric order. Judge directly from the pictures. Save just the panel filename and one letter in answers.csv, one row per panel, without a header, for example 001.png,B. Keep your first choices. No scores, rankings or explanations. Use only this packet. No other files, image processing, browsing, or help. Verify row count and order.
"""
)


def assignment():
    rng = random.Random(601821)
    groups = list(range(1, 201))
    rng.shuffle(groups)
    perms = ["".join(s) for s in itertools.permutations(CANDIDATES)]
    orders = perms * 8
    # Complete the last eight slots with two disjoint sets of four rotations.
    starts = rng.sample([p for p in perms if p[0] == "A"], 2)
    for start in starts:
        orders.extend(start[i:] + start[:i] for i in range(4))
    rng.shuffle(orders)
    return [
        {
            "reader": f"r{1 + i % 3}",
            "panel": f"{1 + i // 3:03d}.png",
            "group": g,
            "order": o,
        }
        for i, (g, o) in enumerate(zip(groups, orders, strict=True))
    ]


def write_csv(path, records):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    temp.replace(path)


def render():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parent))
    from packet import ROOT, write_panel
    from PIL import Image

    meta = json.loads((ROOT / "refs/paths.json").read_text())
    digest = hashlib.sha256()
    for folder in ["r1", "r2", "r3"]:
        place = WORK / folder
        place.mkdir(parents=True, exist_ok=True)
        (place / "instructions.txt").write_text(INSTRUCTIONS)
    for r in check_order():
        path = WORK / r["reader"] / r["panel"]
        tmp = path.with_name(".tmp.png")
        names = ["LR"] + ["HR_" + s for s in r["order"]]
        write_panel(tmp, meta, r["group"], names, POSITIONS)
        tmp.replace(path)
        with Image.open(path) as im:
            digest.update(im.tobytes())
    assert digest.hexdigest() == PANEL_RGB_SHA
    print("Verified native RGB pixels on all 200 panels.")


def check_order():
    rows = assignment()
    assert sorted(r["group"] for r in rows) == list(range(1, 201))
    assert Counter(r["reader"] for r in rows) == {"r1": 67, "r2": 67, "r3": 66}
    assert len({(r["reader"], r["panel"]) for r in rows}) == 200
    counts = Counter(r["order"] for r in rows)
    assert len(counts) == 24 and set(counts.values()) == {8, 9}
    for i in range(4):
        assert Counter(r["order"][i] for r in rows) == {s: 50 for s in CANDIDATES}
    return rows


def raw_answers():
    rows = check_order()
    answers = {}
    for reader in ["r1", "r2", "r3"]:
        directory = WORK / reader
        assert (directory / "instructions.txt").read_text() == INSTRUCTIONS
        expected = [r["panel"] for r in rows if r["reader"] == reader]
        visited = []
        files = [directory / "answers.csv", *sorted(directory.glob("part*.csv"))]
        for part, file in enumerate(files, 1):
            with file.open(newline="") as f:
                for name, letter in csv.reader(f):
                    assert letter in set(CANDIDATES), (reader, name, letter)
                    visited.append(name)
                    answers[reader, name] = (letter, f"{reader}.{part}")
        assert visited == expected, reader
    return answers


def collect():
    answers = raw_answers()
    out = []
    for row in sorted(assignment(), key=lambda r: r["group"]):
        shown, context = answers[row["reader"], row["panel"]]
        choice = row["order"][CANDIDATES.index(shown)]
        out.append(
            {
                "group": row["group"],
                "choice": choice,
                "reader": row["reader"],
                "context": context,
                "panel": row["panel"],
                "order": row["order"],
                "shown_choice": shown,
            }
        )
    file = WORK / "choices.csv"
    write_csv(file, out)
    verify(file)
    print(file)


def verify(path):
    original = sorted(check_order(), key=lambda r: r["group"])
    with path.open(newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 200
    for row, rec in zip(original, data, strict=True):
        assert all(str(v) == rec[k] for k, v in row.items())
        assert rec["context"].split(".")[0] == rec["reader"]
        assert rec["choice"] in set(CANDIDATES)
        assert CANDIDATES[row["order"].index(rec["choice"])] == rec["shown_choice"]
    print(
        "Verified groups 1 through 200, display balance, and every inverse candidate mapping."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_mutually_exclusive_group()
    commands.add_argument(
        "--packet", action="store_true", help="render panels under JOINT_WORK"
    )
    commands.add_argument(
        "--collect",
        action="store_true",
        help="decode three reader CSVs under JOINT_WORK",
    )
    commands.add_argument(
        "--verify",
        type=Path,
        default=HERE / "choices.csv",
        help="check a frozen response table (default: choices.csv next to script)",
    )
    args = p.parse_args()
    if args.packet:
        render()
    elif args.collect:
        collect()
    else:
        verify(args.verify)
