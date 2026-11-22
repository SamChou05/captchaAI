"""Check source extraction, first-trial counts, membership and reproducibility."""

import json
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction

import numpy as np

from extract import ROOT, extract


def verify():
    data = np.load(ROOT / "responses.npz")
    assert set(data.files) == {"main", "test"}
    if "--sources" in sys.argv:
        keys = []
        for k in data.files:
            table, people = extract(k)
            np.testing.assert_array_equal(table, data[k])
            keys.append(people)
        assert not (keys[0] & keys[1])
        print("Verified two pinned source files", flush=True)
    source = data["main"]
    assert source.shape == (49484, 8) and data["test"].shape == (3739, 8)
    sessions = defaultdict(list)
    every = defaultdict(set)
    for who, block, trial, a, b, c, answer, ms in source:
        if len({a, b, c}) == 3:
            key = tuple(sorted([a, b, c]))
            sessions[who].append((key, answer, ms))
            every[key].add(who)
    first = [row[0] for row in sessions.values()]
    for item, _, _ in first:
        assert all(sessions[k][0][0] == item for k in every[item])
    n = 0
    matches = Fraction()
    timed = {k: Fraction() for k in [2, 5, 10]}
    for i, (item, answer, ms) in enumerate(first):
        other = [c for j, (x, c, _) in enumerate(first) if item == x and i != j]
        if other:
            n += 1
            hit = Fraction(other.count(answer), len(other))
            matches += hit
            for k in timed:
                if ms <= k * 1000:
                    timed[k] += hit
    assert n == 91 and matches == Fraction(139, 3)
    assert list(timed.values()) == [0, Fraction(38, 3), Fraction(193, 6)]
    assert len(first) == 215 and np.median([row[2] for row in first]) == 7437
    full = json.loads((ROOT / "summary.json").read_text())["main"]["first"][
        "first_standard"
    ]
    for t, x in timed.items():
        assert full[str(t)]["timely"] == sum(ms <= t * 1000 for _, _, ms in first)
        np.testing.assert_allclose(
            full[str(t)]["peer"]["joint_assessable"]["mean"], float(x / 91)
        )
    for name in ["summary", "matched", "adjustment"]:
        subprocess.run(
            [sys.executable, name + ".py", "--check"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        print("reproduced", name, flush=True)


if __name__ == "__main__":
    verify()
