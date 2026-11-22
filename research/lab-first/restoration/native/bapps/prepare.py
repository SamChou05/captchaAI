"""Read original BAPPS validation archive, keeping only the super-resolution subset."""

import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("archive", nargs="?", default="sr.tar")
args = parser.parse_args()
items = {name: {} for name in ["judge", "ref", "p0", "p1"]}
with open(args.archive, "rb") as source:
    # Downloaded byte range containing the contiguous superres member tree.
    if Path(args.archive).name == "sr.tar":
        source.seek(390867456 - 367001600)
    with tarfile.open(fileobj=source, mode="r|*") as tar:
        for member in tar:
            if not member.name.startswith("val/superres/"):
                if items["judge"]:
                    break
                continue
            if not member.isfile():
                continue
            path = Path(member.name)
            key = path.parent.name
            if key not in items:
                continue
            stream = io.BytesIO(tar.extractfile(member).read())
            if key == "judge":
                value = float(np.load(stream, allow_pickle=False).item())
            else:
                value = np.asarray(Image.open(stream).convert("RGB"))[2::4, 2::4].copy()
                assert value.shape == (64, 64, 3)
            items[key][int(path.stem)] = value
idx = sorted(items["judge"])
assert len(idx) > 10000
for key, rows in items.items():
    assert sorted(rows) == idx
    arr = np.stack([rows[i] for i in idx])
    if key == "judge":
        print(np.unique(arr, return_counts=True), flush=True)
    np.save(key + ".npy", arr)
np.save("id.npy", idx)
