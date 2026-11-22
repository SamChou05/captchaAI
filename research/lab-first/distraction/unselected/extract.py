from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import marks
from outside import fingerprint


def main():
    folder = Path("unselected")
    items = json.load(open(folder / "map.json"))
    assign = json.load(open(folder / "assignment.json"))
    refs = {v: k for k, v in items.items()}
    initial = json.load(open("map.json"))
    second = json.load(open("confirm/map.json"))
    allrows, _ = marks.records()
    hashes = np.stack([fingerprint(s) for s in items.values()])
    keep = [
        k for k, v in initial.items() if np.amin((hashes != fingerprint(v)).sum(1)) > 6
    ]
    known = set(initial.values()) | set(second.values())
    # This metadata does not influence selecting the 160 or computing model predictions.
    validation = {
        k: dict(
            old=name in known,
            screen=(Path("distractors_data/masks") / (name + ".png")).exists(),
        )
        for k, name in items.items()
    }
    (folder / "audit.json").write_text(json.dumps(dict(source=keep, marks=validation)))
    timing = np.load("timing.npz")
    assert len(allrows) == len(timing["worker"])
    selected = []
    for i, r in enumerate(allrows):
        if r["wave"] != 1 or r["photo"] not in refs:
            continue
        r.update(
            id=refs[r["photo"]],
            panel=assign[str(r["worker"])],
            empty_assignment=timing["empty_assignment"][i],
        )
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
            "mask",
            "components",
            "x",
            "y",
            "empty_assignment",
        ],
    )
    np.savez_compressed(folder / "marks.npz", **d)
    print(len(selected), len(keep))


if __name__ == "__main__":
    main()
