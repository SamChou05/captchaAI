"""Collect the six ranking files, validate against mapping.csv and assign midranks."""

import csv
import re
from collections import defaultdict
from pathlib import Path


def ranks(line):
    match = re.fullmatch(r"(S[0-9]{2})\s+([A-L=>\s]+)", line.strip())
    if not match:
        raise ValueError(f"Unexpected row format: {line!r}")
    scene, order = match.groups()
    ranking = {}
    for group in order.replace(" ", "").split(">"):
        members = group.split("=")
        rank = len(ranking) + (len(members) + 1) / 2
        for letter in members:
            if len(letter) != 1 or letter in ranking:
                raise ValueError(f"Invalid candidate {letter!r} in {scene}")
            ranking[letter] = rank
    if "".join(sorted(ranking)) != "ABCDEFGHIJKL" or sum(ranking.values()) != 78:
        raise ValueError(f"Incomplete ranking in {scene}")
    return scene, ranking


def collect():
    packets = defaultdict(list)
    with open("mapping.csv") as f:
        for row in csv.DictReader(f):
            packets[Path(row["arm"], row["packet"])].append(row)
    if len(packets) != 6:
        raise ValueError("Expected six packets")
    rows = []
    for packet, records in packets.items():
        lines = (packet / "rankings.txt").read_text().splitlines()
        parsed = [ranks(line) for line in lines if line.strip()]
        expected = sorted({r["scene_id"] for r in records})
        if [k for k, v in parsed] != expected:
            raise ValueError(f"Expected scenes {expected} in {packet}")
        values = dict(parsed)
        for r in records:
            rows.append(dict(r, rank=values[r["scene_id"]][r["candidate"]]))
    if len(rows) != 600 or len({(r["arm"], r["clip"]) for r in rows}) != 600:
        raise ValueError("Expected each clip once per arm")
    output = Path("rankings.csv.tmp")
    with output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.replace("rankings.csv")
    print("Collected 50 complete scenes, 600 clip ranks.")


if __name__ == "__main__":
    collect()
