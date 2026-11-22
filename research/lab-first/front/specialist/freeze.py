"""Validate all image digests and freeze a JSONL of predictions before key evaluation."""

import json
import sys
from pathlib import Path

from score import digest, jsonl, read


def freeze(manifest, predictions, lockfile):
    src = read(manifest)
    outputs = jsonl(predictions)
    assert [v["id"] for v in outputs] == [v["id"] for v in src]
    for rec, pred in zip(src, outputs):
        assert len(rec["views"]) == 4
        assert [digest(manifest.parent / path) for path in rec["views"]] == pred["sha256"]
        assert 0 <= pred["choice"] < 4 and 0 <= pred["constrained_choice"] < 4
    lock = dict(predictions=digest(predictions), manifest=digest(manifest), count=len(outputs))
    if lockfile.exists():
        assert read(lockfile) == lock
    else:
        lockfile.write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    freeze(*map(Path, sys.argv[1:]))
