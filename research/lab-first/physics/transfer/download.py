"""Fetch the original videos in the fixed cohort and verify every content hash."""

import hashlib, json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

hashes = json.load(open("hashes.json"))


def fetch(row):
    path = Path("data") / row["path"]
    part = path.with_suffix(".part")
    src = path
    if not path.exists():
        subprocess.run(
            [
                "curl",
                "-LsS",
                "-f",
                "--max-time",
                "95",
                "--retry",
                "2",
                row["url"],
                "-o",
                str(part),
            ],
            check=True,
        )
        src = part
    if hashlib.sha256(src.read_bytes()).hexdigest() != hashes[row["id"]]:
        raise ValueError(f"Wrong checksum for {path}")
    if src != path:
        src.replace(path)


Path("data/videos").mkdir(exist_ok=True)
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(fetch, map(json.loads, open("data/blind_manifest.jsonl"))))
