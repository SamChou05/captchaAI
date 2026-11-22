"""Replay suggestions around failed placements in the Virtual Tools research game."""

import argparse
import csv
import json
import math
import runpy
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
HUMAN_DATA = {
    "Original": "original_levels/humans/FullGameSuccessData.csv",
    "Validation": "cv_levels/humans/FullGameSuccessDataCV.csv",
}
ALIASES = {
    "Launch_A": "Launch_B",
    "Launch_B": "Launch_A",
    "BasicAlt": "Basic_v2",
    "DoubleLaunch": "Launch_v2",
    "FallingAlt": "Falling_v2",
    "TableAlt": "Table_v2",
}
RADII = [15, 45, 90, 180]
STEPS = [
    (
        round(radius * math.cos(math.pi * k / 4)),
        round(radius * math.sin(math.pi * k / 4)),
    )
    for k in range(8)
    for radius in RADII
]
DRIVER = """
const {scene, steps} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const results = steps.map(([name,x,y]) => {
  const tool = scene.tools[name];
  if (x<=0 || x>=600 || y<=0 || y>=600 || checkMultiPlaceCollide(tool,[x,y])) return "-";
  const world = JSON.parse(JSON.stringify(scene.world));
  return runGWPlacement(world,tool,[x,y],20,0.1,{},false)[0] ? "1" : "0";
});
process.stdout.write(results.join(""));
"""


def attempts(source, stage):
    records = defaultdict(dict)
    with (source / "data" / HUMAN_DATA[stage]).open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            number = int(row["AttemptNum"])
            if number > 1:
                continue
            key = row["Trial"], row["ID"]
            if number in records[key]:
                old = records[key][number]
                for field in ["Tool", "PosX", "PosY", "SuccessPlace", "Time"]:
                    assert old[field] == row[field], (key, field)
                continue
            records[key][number] = {**row, "line": reader.line_num}
    return records


def jobs(source):
    for stage in HUMAN_DATA:
        scenes = defaultdict(list)
        for (name, _), pair in attempts(source, stage).items():
            if name in ("FridgeMagnet", "Towers_A", "Towers_B"):
                continue
            if 0 not in pair or 1 not in pair:
                continue
            a, b = pair[0], pair[1]
            if a["SuccessPlace"] == "True" or a["Tool"] != b["Tool"]:
                continue
            x, y = float(a["PosX"]), float(a["PosY"])
            dx, dy = float(b["PosX"]) - x, float(b["PosY"]) - y
            if not (dx or dy):
                continue
            direction = math.floor(math.atan2(dy, dx) * 4 / math.pi + 0.5) % 8
            scenes[name].append(
                {
                    "stage": stage,
                    "room": name,
                    "first_line": a["line"],
                    "second_line": b["line"],
                    "delta_ms": int(float(b["Time"]) - float(a["Time"])),
                    "tool": a["Tool"],
                    "x": x,
                    "y": y,
                    "dx": dx,
                    "dy": dy,
                    "direction": direction,
                    "second_success": int(b["SuccessPlace"] == "True"),
                }
            )
        for name, records in sorted(scenes.items()):
            path = (
                source
                / "environment"
                / "Trials"
                / stage
                / (ALIASES.get(name, name) + ".json")
            )
            scene = json.loads(path.read_text())
            scene["world"]["bts"] = 0.01
            yield scene, records


def simulate(engine, context, job):
    scene, records = job
    steps = []
    for r in records:
        for x, y in [(0, 0), (r["dx"], r["dy"]), *STEPS]:
            steps.append([r["tool"], r["x"] + x, r["y"] + y])
    script = context.format("./node_modules", json.dumps(scene["world"])) + DRIVER
    answers = subprocess.run(
        ["node", "-e", script],
        cwd=engine,
        input=json.dumps({"scene": scene, "steps": steps}),
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    assert len(answers) == len(steps)
    for i, r in enumerate(records):
        a, b = answers[34 * i : 34 * i + 2]
        assert a != "1"
        r["replay_first"] = a
        r["replay_second"] = b
        r["grid"] = answers[34 * i + 2 : 34 * (i + 1)]
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="tool-games checkout at 7ecea95")
    parser.add_argument("--write", action="store_true", help="regenerate the CSV")
    args = parser.parse_args()
    engine = args.source.resolve() / "environment" / "pyGameWorld"
    context = runpy.run_path(str(engine / "js_contexts.py"))["context"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = pool.map(
            lambda job: simulate(engine, context, job), jobs(args.source)
        )
        records = [r for batch in batches for r in batch]
    assert len(records) == 441
    target = ROOT / "placements.csv"
    if args.write:
        with target.open("w") as f:
            w = csv.DictWriter(f, records[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    else:
        with target.open() as f:
            saved = list(csv.DictReader(f))
        expected = [{k: str(v) for k, v in r.items()} for r in records]
        assert expected == saved
    mismatches = sum(
        int(r["replay_second"] == "1") != r["second_success"] for r in records
    )
    print(
        f"{len(records)} corrections, {len(records) * 32} perturbed actions, {mismatches} second-outcome mismatches."
    )


if __name__ == "__main__":
    main()
