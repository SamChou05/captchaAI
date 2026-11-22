"""Rebuild the frozen cohort from public metadata and the parent exclusion list."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

DIGEST = "02a154b14673b4e26774b5be15c004968d9c515f05116d1b0e38cce321f6218f"


def identifier(url):
    return "A" + hashlib.sha256(url.encode()).hexdigest()[:10]


def original(parent, rows):
    # Use the same caption screen as the parent experiment.
    sys.path.insert(0, str(parent.resolve()))
    from select_cohort import SAFETY

    old = {
        r["caption"]
        for r in map(json.loads, (parent / "manifest.jsonl").read_text().splitlines())
        if r["split"] == "test"
    }
    assert len(old) == 96
    with Path("train.data").open() as f:
        previous = {r["caption"] for r in csv.DictReader(f)}
    candidates = defaultdict(dict)
    for r in rows:
        cap = r["caption"]
        gen = r["model_name"]
        if (
            gen not in ("wan", "ray2")
            or cap in old
            or cap in previous
            or SAFETY.search(cap + " " + r["action"])
        ):
            continue
        assert gen not in candidates[cap]
        candidates[cap][gen] = identifier(r["video_url"])
    allowed = [k for k, v in candidates.items() if len(v) == 2]
    allowed.sort(key=lambda c: hashlib.sha256(("new-generators-4189|" + c).encode()).digest())
    assert len(allowed) == 255
    return [candidates[c][g] for c in allowed[:224] for g in ("wan", "ray2")]


def main():
    with Path("test.data").open() as f:
        rows = list(csv.DictReader(f))
    clips = {identifier(r["video_url"]): r for r in rows}
    assert len(clips) == len(rows)
    wanted = original(Path(sys.argv[1]), rows)
    records = []
    for i, key in enumerate(wanted):
        row = clips[key]
        records.append(
            {
                "id": key,
                "split": "test",
                "role": "adapt" if i < 128 else "eval",
                "pair": i // 2,
                "caption": row["caption"],
                "generator": row["model_name"],
                "url": row["video_url"],
                "path": f"videos/{key}.mp4",
            }
        )
    blob = "".join(json.dumps(r) + "\n" for r in records)
    assert hashlib.sha256(blob.encode()).hexdigest() == DIGEST
    Path("blind_manifest.jsonl").write_text(blob)


if __name__ == "__main__":
    main()
