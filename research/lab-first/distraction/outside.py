"""Initial brush-label training targets for photos outside the evaluation cohort."""

from collections import defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2, json
from marks import records, parse


def fingerprint(name):
    path = Path("ALLSTIMULI", name + ".jpeg")
    im = cv2.resize(cv2.imread(str(path), 0), (32, 32), interpolation=cv2.INTER_AREA)
    coef = cv2.dct(im.astype(np.float32))[:8, :8].ravel()[1:]
    return coef > np.median(coef)


def run():
    rows, _ = records()
    current = json.load(open("map.json"))
    existing = set(current.values())
    ref = np.stack([fingerprint(s) for s in existing])
    available = set(f.stem for f in Path("ALLSTIMULI").glob("*.jpeg"))
    candidates = available - existing
    unique = {
        name for name in candidates if np.amin((ref != fingerprint(name)).sum(1)) > 6
    }
    marks = defaultdict(list)
    for row in rows:
        if row["wave"] == 1 and row["photo"] in unique:
            marks[row["photo"]].append(row["path"])

    def aggregate(name):
        vals = []
        for src in marks[name]:
            mask = parse(cv2.imread(str(src)))["mask"].astype(np.float32)
            vals.append(cv2.resize(mask, (24, 24), interpolation=cv2.INTER_AREA))
        return np.mean(vals, 0)

    ids = sorted(marks)
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(aggregate, ids))
    np.savez_compressed("external.npz", ids=ids, targets=results)
    print(len(ids), len(candidates) - len(unique))


if __name__ == "__main__":
    run()
