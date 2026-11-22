"""Link Amazon's same-source shift comparisons to recoverable AudioSet excerpts."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch import get

DATA = "https://huggingface.co/datasets/11hu83/audioset20k/resolve/cf8ad995500dcd8510deab0058ad561f5061b224/"
LABELS = "https://raw.githubusercontent.com/amazon-science/avgen-eval-toolkit/9cf014ba2c02551f4494cae685607ca3b5328f43/Human_Annotations/"
# Signed time shift of the sound relative to the original. Positive is delayed.
MS = [-1000, -500, -125, 45, 100, 125, 250, 500, 1000, 2000]


def trials():
    for b in (1, 2):
        f = Path(f"batch{b}_cleaned.csv")
        if not f.exists():
            f.write_bytes(get(LABELS + f.name))
        with f.open() as stream:
            for row in csv.DictReader(stream):
                parts = [row[f"video{i}_fname"].split("_output_01_") for i in (1, 2)]
                if not all(len(p) == 2 for p in parts):
                    continue
                a, b = parts
                assert a[0] == b[0]
                shift1, shift2 = [MS[int(p[1][0])] for p in parts]
                if abs(shift1) == abs(shift2):
                    continue
                s1, s2 = [int(row[f"video{i}_score"][-1]) for i in (1, 2)]
                yield {
                    "id": a[0],
                    "d1": shift1,
                    "d2": shift2,
                    "s1": s1,
                    "s2": s2,
                    "worker": row["_worker_id"],
                    "unit": row["_unit_id"],
                }


def eligible(n=96):
    allowed = {x["id"] for x in trials()}
    with Path("a20.csv").open() as source:
        matches = [
            r
            for r in csv.DictReader(source)
            if r["ytid"] in allowed
            and r["split"] == "eval"
            and 9.8 <= float(r["duration_s"]) <= 10.2
        ]
    matches.sort(key=lambda r: hashlib.sha256(r["ytid"].encode()).hexdigest())
    return matches[:n]


def main():
    for dest, name in [("a20.csv", "clips.csv"), ("a20index", "index.json")]:
        path = Path(dest)
        if not path.exists():
            path.write_bytes(get(DATA + name))
    index = json.loads(Path("a20index").read_text())
    selected = eligible()
    Path("known").mkdir(exist_ok=True)

    def fetch(row):
        key = row["key"]
        shard, start, size = index["members"][f"eval/{key}.mp4"]
        output = Path("known", row["ytid"] + ".mp4")
        if not output.exists():
            output.write_bytes(
                get(DATA + index["shards"][shard], (start, start + size - 1))
            )
        assert output.stat().st_size == size

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, selected))
    print(len(selected))


if __name__ == "__main__":
    main()
