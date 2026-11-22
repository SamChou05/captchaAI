"""Use the official PixMo-Points-Eval URLs, retaining verified image bytes."""

import concurrent.futures
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from penguins import WORK, digest, fetch

SOURCE = "https://huggingface.co/datasets/allenai/pixmo-points-eval/resolve/e237f0491ca49bf8dec04e06fc0c3807a37ef157/data/test-00000-of-00001.parquet"


def metadata():
    path = WORK / "points.parquet"
    fetch(SOURCE, path, 4000000)
    assert digest(path.read_bytes()) == "5a7bf84b8b06ccde4deff7857923686cae3540ecc39212183c010b3a9275c3e0"
    return pq.read_table(path, columns=["label", "points", "image_sha256", "image_url"])


def original(item):
    i, r = item
    path = WORK / "pixmo" / str(i)
    url = r["image_url"]
    if not path.exists():
        if not url.startswith("https://"):
            return None
        try:
            with urllib.request.urlopen(url, timeout=12) as f:
                data = f.read(4 * 2**20)
            if digest(data) != r["image_sha256"]:
                return None
            path.write_bytes(data)
        except OSError:
            return None
    assert digest(path.read_bytes()) == r["image_sha256"]
    return i


def get_masks(i, column):
    # Prefer Arrow buffers to materializing Python booleans.
    arr = column[i].values
    out = []
    for j in range(len(arr)):
        rows = arr[j].values
        flattened = rows.flatten().to_numpy(zero_copy_only=False)
        out.append(flattened.reshape(len(rows), -1))
    return np.stack(out)


def main():
    WORK.mkdir(exist_ok=True)
    for name in ("pixmo", "imgs", "masks"):
        (WORK / name).mkdir(exist_ok=True)
    rows = metadata().to_pylist()
    roster = json.loads(Path("roster.json").read_text())["pixmo"]
    ids = [int(uid[3:]) for uid in roster]
    render = "--images" in sys.argv
    if render:
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            available = list(pool.map(original, [(i, rows[i]) for i in ids]))
        assert ids == available, "Some originally verified source images are no longer available."
    output = []
    mask_table = pq.read_table(WORK / "points.parquet", columns=["masks"])["masks"]
    for i in ids:
        r = rows[i]
        w, h = roster[f"pix{i}"]
        ref = [[t["x"] * w / 100, t["y"] * h / 100] for t in r["points"]]
        name = f"pix{i}"
        masks = get_masks(i, mask_table) if ref else np.empty((0, h, w), bool)
        assert masks.shape == (len(ref), h, w), (name, masks.shape, (w, h))
        np.savez_compressed(WORK / "masks" / f"{name}.npz", masks=masks)
        if render:
            fig = Image.open(WORK / "pixmo" / str(i)).convert("RGB")
            assert (w, h) == fig.size
            fig.save(WORK / "imgs" / f"{name}.png")
        output.append(
            dict(id=name, task="pixmo", label=r["label"].strip(), index=i, ref=ref, width=w, height=h)
        )
    (WORK / "pixmo.json").write_text(json.dumps(output))
    print("PixMo", len(output))


if __name__ == "__main__":
    main()
