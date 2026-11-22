"""Re-evaluate a prior blinded model's initial action and its fixed-tool projections."""

import csv
import json
import sys
from pathlib import Path

from replay import scene, simulate

rooms = json.loads(Path("audit.json").read_text())["rooms"]
report = {}
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        stage = row["stage"]
        name = row["trial_name"]
        x = float(row["x"])
        y = 600 - float(row["y"])
        tool = int(row["tool"])
        outcomes = simulate(scene(stage, name), [[t, x, y] for t in (1, 2, 3)])
        assert int(outcomes[tool - 1] == 1) == int(row["success"])
        assert int(outcomes[tool - 1] >= 0) == int(row["legal"])
        fixed = rooms[name]["policy"]["fixed"]
        report[name] = {
            "stage": stage,
            "tool": tool,
            "x": x,
            "y": y,
            "all_tools": outcomes,
            "selected_outcome": outcomes[tool - 1],
            "fixed_outcome": outcomes[fixed - 1],
        }
assert len(report) == 28
Path("reader.json").write_text(json.dumps(report, indent=2))
