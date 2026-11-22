"""Retrieve and verify the pinned public inputs inside this scratch directory."""

import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILTERS = ROOT / "filters"


def download(entry):
    out = ROOT / entry["file"]
    out.parent.mkdir(exist_ok=True)
    path = out if out.exists() else out.with_suffix(out.suffix + ".part")
    if path != out:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "120",
                entry["url"],
                "-o",
                str(path),
            ],
            check=True,
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Source hash mismatch: {path.name}")
    if path != out:
        path.replace(out)


def experiment():
    with (ROOT / "responses.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["experiment"] == "Daugintis2025"]


def rows():
    return [
        r
        for r in experiment()
        if r["condition"] in {"Best", "Worst"} and float(r["ele_target"]) == 0
    ]


if __name__ == "__main__":
    sources = json.loads((ROOT / "sources.json").read_text())
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(download, sources))
    print("Verified", len(sources), "source files.")
