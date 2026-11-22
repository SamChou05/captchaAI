"""Replay the original first actions with the authors' JS engine."""

import csv
import gzip
import json
import runpy
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if __name__ == "__main__" else Path("tool").resolve()
LOGS = {
    "Original": "original_levels/humans/FullGameSuccessData.csv",
    "Validation": "cv_levels/humans/FullGameSuccessDataCV.csv",
}
ALIAS = {
    "Launch_A": "Launch_B",
    "Launch_B": "Launch_A",
    "FallingAlt": "Falling_v2",
    "TableAlt": "Table_v2",
    "BasicAlt": "Basic_v2",
    "DoubleLaunch": "Launch_v2",
}
MISSING = {"FridgeMagnet", "Towers_A", "Towers_B"}
SOURCE = {"prior": "ablations_pri_mem", "ssup": "ssup_full"}
DRIVER = """
const {scene, steps} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const results = steps.map(([name,x,y]) => {
 const tool = scene.tools['obj'+name];
 if(x<=0 || x>=600 || y<=0 || y>=600 || checkMultiPlaceCollide(tool,[x,y])) return -1;
 const world = JSON.parse(JSON.stringify(scene.world));
 return runGWPlacement(world,tool,[x,y],20,0.1,{},false)[0] ? 1 : 0;
});
process.stdout.write(JSON.stringify(results))
"""


def read(path):
    with path.open() as f:
        yield from enumerate(csv.DictReader(f), 2)


def humans(stage):
    groups = defaultdict(list)
    for i, r in read(ROOT / "data" / LOGS[stage]):
        groups[r["Trial"], r["ID"]].append((i, r))
    ids = sorted({key[1] for key in groups})
    for (name, uid), rows in groups.items():
        first = min(int(v["TrialOrder"]) for _, v in rows)
        rows = sorted(
            [(i, v) for i, v in rows if int(v["TrialOrder"]) == first],
            key=lambda iv: int(iv[1]["AttemptNum"]),
        )
        i, r = rows[0]
        assert r["AttemptNum"] == "0"
        successes = [
            int(v["AttemptNum"]) + 1 for _, v in rows if v["SuccessPlace"] == "True"
        ]
        finite = [
            int(v["AttemptNum"]) + 1
            for _, v in rows
            if v["SuccessPlace"] == "True" and int(v["Time"]) <= 120000
        ]
        yield {
            "first_win": min(successes, default=0),
            "first_win120": min(finite, default=0),
            "stage": stage,
            "room": name,
            "source": "human",
            "person": ids.index(uid),
            "line": i,
            "tool": int(r["Tool"][-1]),
            "x": float(r["PosX"]),
            "y": float(r["PosY"]),
            "ms": int(r["Time"]),
            "order": int(r["TrialOrder"]),
            "pass1": int(r["SuccessPlace"] == "True"),
            "end": int(r["SuccessTrial"] == "True"),
            "tries": max(int(v["AttemptNum"]) for _, v in rows) + 1,
        }


def auto(stage, source):
    d = (ROOT / "data" / LOGS[stage]).parents[1] / "models"
    for i, r in read(d / (SOURCE[source] + ".csv")):
        if r["AttemptNum"] != "0":
            continue
        yield {
            "stage": stage,
            "room": r["Trial"],
            "source": source,
            "person": int(r["Idx"]),
            "line": i,
            "tool": int(r["Tool"][-1]),
            "x": float(r["PosX"]),
            "y": float(r["PosY"]),
            "pass1": int(r["TotalAttempts"] == "1"),
            "tries": int(r["TotalAttempts"]),
            "end": int(r["TotalAttempts"]) < 11,
        }


@cache
def scene(stage, name):
    s = json.loads(
        (
            ROOT / "environment/Trials" / stage / (ALIAS.get(name, name) + ".json")
        ).read_text()
    )
    s["world"]["bts"] = 0.01
    return s


def simulate(s, steps):
    engine = ROOT / "environment/pyGameWorld"
    ctx = runpy.run_path(str(engine / "js_contexts.py"))["context"]
    script = ctx.format("./node_modules", json.dumps(s["world"])) + DRIVER
    ret = subprocess.run(
        ["node", "-e", script],
        input=json.dumps({"scene": s, "steps": steps}),
        text=True,
        cwd=engine,
        capture_output=True,
        check=True,
    )
    return json.loads(ret.stdout)


def run(job):
    (stage, room), rows = job
    path = Path("cache") / (stage + "_" + room + ".json")
    if path.exists():
        return
    s = scene(stage, room)
    steps = []
    for v in rows:
        ts = [1, 2, 3] if v["source"] == "human" else [v["tool"]]
        steps.extend([t, v["x"], v["y"]] for t in ts)
    begin = time.monotonic()
    answers = iter(simulate(s, steps))
    err = defaultdict(int)
    for v in rows:
        if v["source"] == "human":
            v["swaps"] = [next(answers) for _ in range(3)]
            v["outcome"] = v["swaps"][v["tool"] - 1]
        else:
            v["outcome"] = next(answers)
        if v["outcome"] != v["pass1"]:
            err[v["source"]] += 1
    assert next(answers, None) is None
    path.write_text(
        json.dumps(
            {
                "rows": rows,
                "seconds": time.monotonic() - begin,
                "calls": len(steps),
                "errors": dict(err),
            }
        )
    )
    print(room, len(steps), dict(err), round(time.monotonic() - begin, 2), flush=True)


def main():
    Path("cache").mkdir(exist_ok=True)
    jobs = defaultdict(list)
    people = []
    for stage in LOGS:
        accepted = set()
        for v in humans(stage):
            people.append(v)
            if v["room"] in MISSING:
                continue
            jobs[stage, v["room"]].append(v)
            accepted.add(v["room"])
        for source in SOURCE:
            for v in auto(stage, source):
                if v["room"] in accepted:
                    jobs[stage, v["room"]].append(v)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run, jobs.items()))
    allrows = []
    num = 0
    total_seconds = 0
    ref = {(v["stage"], v["line"]): v for v in people}
    for stage, name in sorted(jobs):
        cachefile = Path("cache") / (stage + "_" + name + ".json")
        job = json.loads(cachefile.read_text())
        assert len(job["rows"]) == len(jobs[stage, name])
        num += job["calls"]
        total_seconds += job["seconds"]
        for v, expected in zip(job["rows"], jobs[stage, name], strict=True):
            assert all(
                v[k] == expected[k]
                for k in ["line", "stage", "room", "source", "tool", "x", "y"]
            )
            if v["source"] == "human":
                assert v["outcome"] == v["pass1"]
                v.update(ref[stage, v["line"]])
            allrows.append(v)
    allrows.extend(v for v in people if v["room"] in MISSING)
    with gzip.open("actions.jsonl.gz", "wt") as out:
        for v in allrows:
            print(json.dumps(v, separators=(",", ":")), file=out)
    print(f"{num} placement checks, {total_seconds:.2f} summed job seconds")


if __name__ == "__main__":
    main()
