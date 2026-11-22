"""Build the per-slot table from independent RQI/NR result shards."""

import csv
import gzip
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESTORATION = Path(os.environ.get("RESTORATION_CODE", HERE.parent))


def feature(name):
    items = {}
    for path in sorted(Path(".").glob(name + "-*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            assert r["group"] not in items, (name, r["group"])
            items[r["group"]] = r
    assert set(items) == set(range(1, 201)), (name, len(items))
    return items


def main():
    names = ["musiq", "topiq_nr", "rqi_native", "rqi_half"]
    files = {name: feature(name) for name in names}
    with gzip.open(RESTORATION / "automatic.csv.gz", "rt") as f:
        original = list(csv.DictReader(f))
    out = []
    for i in range(1, 201):
        for j, slot in enumerate("ABCD"):
            source = original[len(out)]
            assert i == int(source["group"]) and slot == source["slot"]
            key = source["source_hash"]
            assert all(s[i]["source_hash"] == key for s in files.values())
            metric = {k: files[k][i][k][j] for k in ["musiq", "topiq_nr"]}
            for k in ["rqi_lr", "rqi_gt"]:
                native = files["rqi_native"][i][k][j]
                half = files["rqi_half"][i][k][j]
                metric[k] = (2 * native + half) / 3
                metric[k + "_native"] = native
                metric[k + "_half"] = half
            assert all(math.isfinite(v) for v in metric.values())
            out.append(dict(group=i, slot=slot, source_hash=key, **metric))
    tmp = Path("features.partial")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    tmp.replace("features.csv")


if __name__ == "__main__":
    main()
