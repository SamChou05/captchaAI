"""Counterbalance the source of category templates between two blinded readers."""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from second import cells

if __name__ == "__main__":
    root = Path(sys.argv[1])
    read = lambda name: json.loads((root / name).read_text())
    items = read("manifest.json")
    refs = read("template_manifest.json")
    gt = read("template_key.json")
    spec = {
        r["id"]: r["choice"]
        for r in map(json.loads, Path(sys.argv[2]).read_text().splitlines())
    }
    records = {name: {} for name in ["p", "q"]}
    order = sorted(refs, key=lambda r: r["category"])
    rng = random.Random(15951)
    rng.shuffle(order)
    different = 0
    same = 0
    assigned = {}
    for r in order:
        ident = r["id"]
        if gt[ident] != spec[ident]:
            side = different % 2
            different += 1
        else:
            side = same % 2
            same += 1
        category = r["category"]
        assigned[category] = {
            "curated_arm": ["p", "q"][side],
            "curated": gt[ident],
            "automatic": spec[ident],
        }
        for n, arm in enumerate(["p", "q"]):
            k = gt[ident] if side == n else spec[ident]
            records[arm][category] = r["views"][k]
    rng.shuffle(items)
    for arm, templates in records.items():
        cells(items, root, Path("balanced") / arm, templates)
    Path("balanced/assignment.json").write_text(json.dumps(assigned, indent=2))
    Path("balanced/order.json").write_text(json.dumps([r["id"] for r in items]))
