"""Hydrate the compact replay in a scratch copy using the pinned public vote CSV."""

import csv
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

from data.prepare import SOURCES

ROOT = Path(__file__).resolve().parent


def main():
    url, expected = SOURCES["tap.csv"]
    source = ROOT / "data/tap.csv"
    data = (
        source.read_bytes()
        if source.exists()
        else subprocess.check_output(["curl", "--retry", "2", "-fsSL", url])
    )
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Google vote CSV does not match the pinned revision")
    if not source.exists():
        source.write_bytes(data)
    with gzip.open(ROOT / "metadata.jsonl.gz", "rt") as f:
        items = list(map(json.loads, f))
    for item, vote in zip(
        items, csv.DictReader(data.decode().splitlines()), strict=True
    ):
        for k in ["img_id", "object_id", "split"]:
            assert item[k] == vote[k]
        item["raters_marked_tappable"] = int(vote["raters_marked_tappable"])
    assert len(items) == 18667
    (ROOT / "items.jsonl").write_text(
        "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in items)
    )
    qwen = ROOT / "visual/qwen.jsonl"
    qwen.write_bytes(gzip.decompress((ROOT / "visual/qwen.jsonl.gz").read_bytes()))
    print("Restored 18,667 items and frozen Qwen scores.")


if __name__ == "__main__":
    main()
