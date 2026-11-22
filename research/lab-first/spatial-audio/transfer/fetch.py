"""Acquire static trial logs and source head-related responses from the original authors."""

import csv
import hashlib
import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REV = "65785fffe1b543f45421ff0a36603f81ca70392d"
ROOT = f"https://raw.githubusercontent.com/yuchen-tsai/Hear-to-Hear/{REV}"
SOFA = "https://sofacoustics.org/data/database/hutubs/"
TSP = "https://www.mmsp.ece.mcgill.ca/Documents/Data/TSP-Speech-Database/"
BACKGROUND = [
    1,
    3,
    6,
    9,
    13,
    18,
    22,
    26,
    30,
    34,
    38,
    42,
    46,
    50,
    54,
    58,
    62,
    66,
    70,
    74,
    78,
    82,
    89,
    93,
]


def acquire(job):
    url, name, sha = job
    p = Path(name)
    if not p.exists():
        p.parent.mkdir(exist_ok=True, parents=True)
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        content = resp.content
    else:
        content = p.read_bytes()
    if sha:
        assert (
            hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == sha
        )
    if not p.exists():
        p.write_bytes(content)


def read_logs():
    paths = sorted(Path("logs").glob("u*/*/localization_*.csv"))
    out = []
    for path in paths:
        listener, method = path.parts[1:3]
        with path.open() as src:
            for row in csv.DictReader(src):
                file = row["audio_file"].replace(chr(92), "/").split("/")[-1]
                out.append(dict(row, listener=listener, method=method, file=file))
    return out


def main():
    acquire(
        (
            f"https://api.github.com/repos/yuchen-tsai/Hear-to-Hear/git/trees/{REV}?recursive=1",
            "hth.tree",
            None,
        )
    )
    tree = json.loads(Path("hth.tree").read_text())
    assert tree["sha"] == REV
    jobs = [
        (f"{ROOT}/{v['path']}", v["path"], v["sha"])
        for v in tree["tree"]
        if re.fullmatch(
            r"logs/u[0-9]+/((g|u|eu)/localization|(u|uh|euh)/pairwise)_.*[.]csv",
            v["path"],
        )
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(acquire, jobs))
    rows = read_logs()
    hrirs = sorted(
        {r["winner_id"] + ".sofa" for r in rows if r["winner_id"].startswith("pp")}
    )
    print(len(rows), len(hrirs), hrirs, flush=True)
    hrirs += [f"pp{i}_HRIRs_measured.sofa" for i in BACKGROUND]
    jobs = [(SOFA + file, file, None) for file in hrirs if not Path(file).exists()]
    if not Path("48k.zip").exists():
        jobs.append((TSP + "48k.zip", "48k.zip", None))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(acquire, jobs))
    sha = json.loads(Path("source_hashes.json").read_text())
    for name, expected in sha.items():
        with Path(name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
    summary = {}
    for condition in ["u", "uh", "euh"]:
        times = []
        paths = list(Path("logs").glob(f"u*/{condition}/pairwise*.csv"))
        for path in paths:
            with path.open() as src:
                times.extend(float(row["rt_s"]) for row in csv.DictReader(src))
        summary[condition] = {
            "sessions": len(paths),
            "responses": len(times),
            "median_seconds": statistics.median(times),
            "mean_total_seconds_per_session": sum(times) / len(paths),
        }
    Path("pairwise.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
