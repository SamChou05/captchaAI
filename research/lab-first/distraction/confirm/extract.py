import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import marks
from outside import fingerprint


def main():
    out = Path("confirm")
    mapping = json.load(open(out / "map.json"))
    cond = json.load(open(out / "strata.json"))
    assigned = json.load(open(out / "assignment.json"))
    lookup = {v: k for k, v in mapping.items()}
    old = json.load(open("map.json"))
    assert not set(old.values()) & set(mapping.values())
    existing = np.stack([fingerprint(s) for s in old.values()])
    assert all(
        np.amin((existing != fingerprint(name)).sum(1)) > 6 for name in mapping.values()
    )
    rows, _ = marks.records()
    selected = []
    for r in rows:
        uid = lookup.get(r["photo"])
        if not uid or r["returning"]:
            continue
        state = cond[uid]
        panel = assigned[str(r["worker"])]
        if r["wave"] == 1 and state == "high":
            panel = 0
        r.update(id=uid, stratum=state, panel=panel)
        selected.append(r)
    with ThreadPoolExecutor(3) as pool:
        for r, v in zip(selected, pool.map(marks.compute, selected)):
            r.update(v)
    d = marks.bundle(
        selected,
        [
            "id",
            "worker",
            "panel",
            "seconds",
            "position",
            "first_assignment",
            "stratum",
            "mask",
            "components",
            "x",
            "y",
        ],
    )
    np.savez_compressed(out / "marks.npz", **d)
    print(len(selected))


if __name__ == "__main__":
    main()
