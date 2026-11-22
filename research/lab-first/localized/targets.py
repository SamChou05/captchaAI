"""Make sparse supervision proxies and join independent creator preferences."""

from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label, find_objects

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
DATA = ROOT / "data"
NSEEDS = 5


def isolate(a):
    # Google describes disks of radius .05 H. Require a single connected region
    # of that size with peak <=1/3 (mark by one of three raters), away from borders,
    # and uniform interior. Compare to an ideal disk at the component centroid.
    ids, n = label(a >= 43)
    centers = []
    for i, region in enumerate(find_objects(ids), 1):
        if region is None:
            continue
        h, w = (s.stop - s.start for s in region)
        if not (46 <= h <= 54 and 46 <= w <= 54):
            continue
        if any(s.start <= 1 or s.stop >= 511 for s in region):
            continue
        mask = ids[region] == i
        if a[region][mask].max() != 85:
            continue
        y, x = np.nonzero(mask)
        yy, xx = np.mgrid[-4 : h + 4, -4 : w + 4]
        disk = (yy - y.mean()) ** 2 + (xx - x.mean()) ** 2 <= 24**2
        test = np.pad(mask, 4)
        overlap = (disk & test).sum() / (disk | test).sum()
        if overlap >= 0.94:
            centers.append(
                [
                    float(x.mean() + region[1].start + 0.5) / 512,
                    float(y.mean() + region[0].start + 0.5) / 512,
                ]
            )
    return centers


def main():
    rows = list(csv.DictReader(open(DATA / "items.csv")))
    assert all(rows[i]["id"] < rows[i + 1]["id"] for i in range(len(rows) - 1))
    eligible = {
        Path(r["filename"]).stem: i for i, r in enumerate(rows) if r["split"] == "test"
    }
    pairs = defaultdict(list)
    with (WORK / "picktest.csv").open() as f:
        for p in csv.DictReader(f):
            u, v = (eligible.get(p["image_" + str(i) + "_uid"]) for i in (0, 1))
            if u is None or v is None:
                continue
            assert rows[u]["prompt_hash"] == rows[v]["prompt_hash"] and u != v
            left = min(u, v)
            pairs[left, max(u, v)].append(
                float(p["label_0" if left == u else "label_1"])
            )
    with (DATA / "pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "prompt_hash",
                "left",
                "right",
                "source_rows",
                "left_votes",
                "right_votes",
                "tie_rows",
            ]
        )
        for (u, v), votes in sorted(pairs.items()):
            w.writerow(
                [
                    rows[u]["prompt_hash"],
                    rows[u]["id"],
                    rows[v]["id"],
                    len(votes),
                    votes.count(1.0),
                    votes.count(0.0),
                    votes.count(0.5),
                ]
            )
    rng = np.random.default_rng(2381)
    patches = []
    uniform = np.zeros((NSEEDS, len(rows), 2))
    solitary = np.zeros_like(uniform)
    locations = {}
    present = []
    for i, r in enumerate(rows):
        a = np.asarray(Image.open(WORK / "maps" / (r["id"] + ".png")))
        present.append(a.max() > 0)
        patches.append(a.reshape(16, 32, 16, 32).mean(axis=(1, 3)).ravel() / 255)
        if r["split"] != "train" or not present[-1]:
            continue
        ids = np.searchsorted(
            np.cumsum(a.ravel(), dtype=np.int64),
            rng.uniform(0, float(a.sum()), NSEEDS),
            side="right",
        )
        y, x = np.divmod(ids, 512)
        uniform[:, i, 0] = (x + 0.5) / 512
        uniform[:, i, 1] = (y + 0.5) / 512
        points = isolate(a)
        if points:
            locations[r["id"]] = points
            solitary[:, i] = np.array(points)[rng.integers(0, len(points), NSEEDS)]
    np.savez_compressed(
        DATA / "targets.npz",
        map16=np.array(patches).astype(np.float32),
        sparse=uniform,
        isolated=solitary,
        present=present,
    )
    test = np.array([r["split"] == "test" for r in rows])
    np.save(DATA / "test_present.npy", np.asarray(present)[test])
    print(
        "pairs",
        len(pairs),
        "disk images",
        len(locations),
        "disk count",
        sum(map(len, locations.values())),
    )


if __name__ == "__main__":
    main()
