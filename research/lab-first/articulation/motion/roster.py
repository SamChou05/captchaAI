"""Replicate the hinge-side study on 32 fresh assets from each of four categories."""

import hashlib
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
seen = set(json.loads((source / "roster.json").read_text()))
keys = []
for category in ["wall_cabinet", "sink_cabinet", "refrigerator", "door"]:
    items = json.loads((source / ".work" / f"index_{category}.json").read_text())
    pool = {f"{r['category']}/{r['source']}/{r['model_id']}" for r in items} - seen
    assert len(pool) >= 32
    candidates = sorted(
        pool,
        key=lambda k: hashlib.sha256(("motion-repl-2105:" + k).encode()).hexdigest(),
    )
    keys.extend(candidates[:32])
assert len(keys) == len(set(keys)) == 128 and not set(keys) & seen
print(json.dumps(keys, indent=2))
