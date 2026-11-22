"""Check the recorded choices against the archived synthetic geometry."""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile


def main():
    base = Path(__file__).parent
    with ZipFile(base / "mend-the-mosaic.zip") as z:
        key = json.loads(z.read("mend-the-mosaic/key.json"))["trials"]
    with (base / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(key) == 48
    pairs = defaultdict(dict)
    for form in ("A", "B"):
        ids = sorted(t for t, r in key.items() if r["form"] == form)
        random.Random(734).shuffle(ids)
        group = [r for r in rows if r["form"] == form]
        assert [r["id"] for r in group] == ids
        for r in group:
            item = key[r["id"]]
            role = item["roles"][int(r["choice"]) - 1]
            assert role in (0, 1, 2, 3)
            pairs[item["base_id"]][item["n"]] = role
    assert len(pairs) == 24
    print("Four-piece fits", sum(p[4] < 2 for p in pairs.values()))
    print("Same finish", sum(p[4] % 2 == p[2] % 2 for p in pairs.values()))
    for size in (2, 4):
        print(
            f"Closer scale, {size} candidates", sum(p[size] % 2 for p in pairs.values())
        )


if __name__ == "__main__":
    main()
