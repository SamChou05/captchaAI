"""Select the data from the replica's static proposals, keeping approved poses sealed."""

import json
import os
import random
import sys
from pathlib import Path

import numpy as np

REPLICA = Path(os.environ.get("REPLICA", "../replica"))
sys.path.insert(0, str(REPLICA.resolve()))
from geometry import boxes, candidates


def main():
    roster = json.loads((REPLICA / "assets.json").read_text())
    pool = []
    for obj in roster:
        labels = {p["pid"]: p["label"] for p in obj["parts"]}
        path = REPLICA / ".work/models" / obj["id"] / "gltf.json"
        static = boxes(json.loads(path.read_text()))
        # Eligibility only. Pivot, angle range and correction records are unused.
        for joint in obj["joints"]:
            pid = joint["pid"]
            if (
                labels[pid] != "door"
                or joint["type"] != "revolute"
                or pid not in static
            ):
                continue
            axis = np.array(joint["axis"])
            if abs(axis[1]) / np.linalg.norm(axis) < np.cos(np.pi / 12):
                continue
            proposal = candidates(pid, static, labels)
            pool.append(
                dict(
                    source=obj["id"] + "p" + str(pid),
                    asset=obj["id"],
                    object_key=obj["key"],
                    pid=pid,
                    glb_bytes=obj["glb_size"],
                    url=obj["urls"]["segmented_glb_url"],
                    **proposal,
                )
            )
    pool.sort(key=lambda r: r["source"])
    assert len(roster) == 128 and len(pool) == len({r["source"] for r in pool}) == 198
    defaults = [r for r in pool if r["cause"] == "default"]
    controls = [
        r for r in pool if r["cause"] != "default" and r["glb_bytes"] <= 1500000
    ]
    assert len(defaults) == 20 and len(controls) == 96
    sample = defaults + random.Random(714821).sample(controls, 20)
    for mode, seed, prefix in [("flat", 624813, "V"), ("texture", 994820, "T")]:
        perm = sample.copy()
        rng = random.Random(seed)
        rng.shuffle(perm)
        for i, row in enumerate(perm, 1):
            row[mode] = {"id": f"{prefix}{i:03d}", "a_pose": rng.randrange(2)}
    sample.sort(key=lambda r: r["source"])
    Path("sample.json").write_text(json.dumps(sample, indent=2) + "\n")
    manifest = {r["asset"]: r["glb_bytes"] for r in sample}
    print(
        len(sample), "doors", len(manifest), "objects", sum(manifest.values()), "bytes"
    )


if __name__ == "__main__":
    main()
