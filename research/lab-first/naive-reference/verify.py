"""Check the exact packet matching, independent counts and reported metrics."""

import hashlib
import json
from pathlib import Path


def verify():
    expected = json.load(open("digests.json"))
    for name in ["packet.jsonl", "tan_packet.jsonl", "board.png"]:
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected[name], (
            name
        )
    for pool, n, total, correct, first, initial in [
        ("calibration", 134, 2405, 1428, 35, 19),
        ("tan", 127, 1869, 985, 160, 93),
    ]:
        rows = list(map(json.loads, open(f"data/{pool}.jsonl")))
        assert len({r["id"] for r in rows}) == len(rows) == n
        observations = [
            (v["response"] == r["target"], v["order"] == 1)
            for r in rows
            for v in r["votes"]
        ]
        assert len(observations) == total
        assert sum(h for h, _ in observations) == correct
        assert sum(i for _, i in observations) == first
        assert sum(h and i for h, i in observations) == initial
        report = json.load(open(f"results/{pool}.json"))
        assert report["description"]["all/all"]["pct"] == correct / total
        for r in rows:
            assert len(set(v["person"] for v in r["votes"])) == len(r["votes"])
            if pool == "tan":
                assert len(r["reported"]) == 8
    matched = [
        p
        for p, h in expected.items()
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
    ]
    print(
        "Verified counts, identities, packets. Byte-identical outputs:",
        len(matched),
        "of",
        len(expected),
    )
    if len(matched) != len(expected):
        print("Changed vs macOS reference", set(expected) - set(matched))


if __name__ == "__main__":
    verify()
