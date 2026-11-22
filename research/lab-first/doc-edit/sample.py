"""Match source slides by exact text, independently of the annotations."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

BASE = Path("corpus/data")
TYPES = ["nojitter", "alignment", "layout"]


def objects(key):
    return json.loads((BASE / "descriptions" / f"slide_{key}.json").read_text())[
        "elements"
    ]


def votes(key):
    labels = json.loads((BASE / "annotations" / f"slide_{key}.json").read_text())[
        "annotations"
    ]
    label = next(r for r in labels if r["design_deficiency"] == "Occluded Content")
    if label["response"]:
        return 3 if label["has_strong_agreement"] else 2
    return 0 if label["has_strong_agreement"] else 1


def run():
    groups = defaultdict(lambda: defaultdict(list))
    with (BASE / "metadata.csv").open() as f:
        for row in csv.DictReader(f):
            text = tuple(
                sorted(
                    " ".join(o["textContent"].split())
                    for o in objects(row["id"])
                    if o.get("textContent")
                )
            )
            if sum(map(len, text)) < 12:
                continue
            digest = hashlib.sha256(
                json.dumps(text, ensure_ascii=False).encode()
            ).hexdigest()
            groups[row["source_type"], digest][row["alteration"]].append(row["id"])
    sources = defaultdict(list)
    for (src, digest), rows in groups.items():
        if all(len(rows[k]) == 1 for k in TYPES):
            sources[src].append((digest, rows))
    chosen = []
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    for src, items in sources.items():
        for rank, (digest, rows) in enumerate(sorted(items)[:limit]):
            for k in TYPES:
                chosen.append(
                    {
                        "source": src,
                        "family": digest,
                        "order": rank,
                        "version": k,
                        "id": rows[k][0],
                        "original": rows["nojitter"][0],
                    }
                )
    chosen.sort(key=lambda r: (r["order"], r["source"], r["version"]))
    assert len({x["family"] for x in chosen}) * 3 == len(chosen)
    with Path("manifest.jsonl").open("w") as out:
        for r in chosen:
            print(json.dumps(r), file=out)
    print({k: len(v) for k, v in sources.items()}, len(chosen))


if __name__ == "__main__":
    run()
