"""Read Oxford's independent dot sets and create count/location/heldout splits."""

import csv
import gzip
import hashlib
import io
import json
import random
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

WORK = Path(".work")
SOURCE = "https://thor.robots.ox.ac.uk/penguins/"
SITES = ["DAMOa", "LOCKb", "NEKOb", "HALFc", "PETEe", "SPIGa", "GEORa", "NEKOc"]
RADIUS = 0.025


def fetch(url, path, limit, part=False):
    if path.exists():
        return
    args = ["curl", "-fsSL", "--retry", "1", "--max-time", "180", "--max-filesize", str(limit)]
    if part:
        args += ["--range", f"0-{limit - 1}"]
    body = subprocess.check_output([*args, url])
    assert len(body) <= limit
    path.write_bytes(body)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def points(a):
    if a is None or not np.isfinite(np.asarray(a, float)).any():
        return np.empty((0, 2))
    p = np.asarray(a, float).reshape(-1, 2)
    return p[np.isfinite(p).all(axis=1)]


def annotations():
    path = WORK / "dots.tgz"
    fetch(SOURCE + "CompleteAnnotations_2016-07-11.tgz", path, 50 * 2**20)
    assert digest(path.read_bytes()) == "dc77553ea6f0894e41d7314179bf7f75b4e4c9a62279311732edbda4e3e3d544"
    with tarfile.open(path) as tar:
        f = next(t for t in tar if t.name.endswith("/roi.tsv"))
        lines = csv.reader(io.TextIOWrapper(tar.extractfile(f)))
        next(lines)
        sizes = {
            line[0]: np.array([int(x) for x in line[1:] if x]).reshape(-1, 2).max(0) for line in lines if line
        }
        for entry in tar:
            if not entry.name.endswith(".mat"):
                continue
            for data in loadmat(tar.extractfile(entry))["dots"].ravel():
                sets = data["xy"].ravel()
                if len(sets) < 8:
                    continue
                name = str(data["imName"].item())
                yield name, sizes[name.split("_")[0]], sets


def assign(src, ref, rad):
    distance = cdist(points(src), points(ref))
    left, right = linear_sum_assignment(distance / rad + 10000 * (distance > rad))
    ok = distance[left, right] <= rad
    return left[ok], right[ok]


def reference(sets, rad):
    k = len(sets[0])
    if k < 2 or k > 6 or len(sets[1]) != k or len(sets[2]) != k:
        return None
    # Three *different* volunteers supply locations. Require at least
    # two complete sets that match the independent count and each other.
    for i, j in [(3, 4), (3, 5), (4, 5)]:
        if len(sets[i]) != k or len(sets[j]) != k:
            continue
        left, right = assign(sets[i], sets[j], rad)
        if len(left) == k:
            return (sets[i][left] + sets[j][right]) / 2
    return None


def unpack_pictures():
    images = {}
    for site in SITES:
        path = WORK / f"{site}-8.tgz"
        fetch(SOURCE + site + ".tgz", path, 8 * 2**20, True)
        assert path.stat().st_size == 8 * 2**20
        try:
            with gzip.open(path) as fp, tarfile.open(fileobj=fp, mode="r|") as t:
                for member in t:
                    if member.name.lower().endswith(".jpg"):
                        images[Path(member.name).stem] = t.extractfile(member).read()
        except (EOFError, tarfile.ReadError):
            pass  # intentionally truncated at a fixed byte offset
    return images


def rows(render):
    roster = json.loads(Path("roster.json").read_text())["penguins"]
    images = unpack_pictures() if render else {}
    folder = WORK / "imgs"
    folder.mkdir(exist_ok=True)
    full = []
    packet = []
    counts = dict(total_frames=0, unanimous_2_to_6=0)
    for frame, wh, rawsets in annotations():
        counts["total_frames"] += 1
        sets = [points(a) for a in rawsets]
        random.Random(frame).shuffle(sets)
        rad = np.linalg.norm(wh) * RADIUS
        if 2 <= len(sets[0]) <= 6 and len(sets[1]) == len(sets[0]) == len(sets[2]):
            counts["unanimous_2_to_6"] += 1
        ref = reference(sets, rad)
        if ref is not None:
            full.append(
                dict(
                    id=frame,
                    site=frame[:5],
                    rad=rad,
                    ref=ref.tolist(),
                    observers=[p.tolist() for p in sets[6:]],
                )
            )
        if frame not in roster:
            continue
        # Pick at most one eligible quarter-frame by fixed hash. Audit and
        # reference eligibility never consult the evaluation volunteers.
        w, h = map(int, wh)
        boxes = [
            (i * w // 2, j * h // 2, (i + 1) * w // 2, (j + 1) * h // 2) for i in range(2) for j in range(2)
        ]
        random.Random("tile" + frame).shuffle(boxes)
        for box in boxes:
            lo = np.array(box[:2])
            hi = np.array(box[2:])
            local = [a[((a >= lo) & (a < hi)).all(1)] - lo for a in sets]
            # Radius is 5% of tile diagonal, 2.5% of full-frame diagonal.
            ref = reference(local, rad)
            if ref is None:
                continue
            width, height = map(int, hi - lo)
            assert [width, height] == roster[frame]
            if render:
                image = Image.open(io.BytesIO(images[frame]))
                assert image.size == (w, h)
                image.crop(box).save(folder / (frame + ".png"))
            packet.append(
                dict(
                    id=frame,
                    task="penguin",
                    label="penguins",
                    site=frame[:5],
                    rad=rad,
                    width=width,
                    height=height,
                    ref=ref.tolist(),
                    box=box,
                    observers=[p.tolist() for p in local[6:]],
                )
            )
            break
    assert len(packet) == len(roster)
    (WORK / "whole.json").write_text(json.dumps(dict(counts=counts, rows=full)))
    (WORK / "penguins.json").write_text(json.dumps(packet))
    print(counts, len(full), len(packet))


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    rows("--images" in sys.argv)
