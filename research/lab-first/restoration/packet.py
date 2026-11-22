"""Build randomized 512-pixel triplets using specialist scores for selection."""

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import ROOT, cols, rows

RUBRIC = """Compare the two super-resolution outputs to the low-resolution reference. On each whole panel the left image is the reference, the middle image is A, the right image is B. Each original image is shown at its native resolution. Which restoration is better overall?

Apply both criteria together. First, compare the content to the reference. Look for objects added or lost, changes to shape or identity, invented text, and changes to materials or relationships. Second, assess whether the result looks like a plausible high-resolution photograph. Check whole-scene coherence and details such as faces, lines, edges, windows and textures. Weigh the most objectionable distortions in making a single holistic preference. Favor a strict choice whenever there is a meaningful difference. Use T only when the candidates are so similar in quality and appearance that you cannot reasonably prefer one.

Use view_image to inspect each whole PNG, one panel at a time if needed, in the order of queue.txt. No image processing, scripts making judgments, external tools or sources, file metadata, messages to other readers, or prior study information. Stay in this directory. Write answers.csv progressively as headerless rows file,A/B/T (e.g. 001.png,A), one row per file in order, and verify all names and choices. Report your assigned count, path and whether broader study context was visible. These are scientific judgments. No ground truth or feedback is supplied.
"""


def write_panel(output, meta, group, names, positions):
    height = max(y for _, y in positions) + 512
    pixels = np.full((height, 1536, 3), 255, dtype=np.uint8)
    for name, (x, y) in zip(names, positions, strict=True):
        sha = meta[f"test_out_domain_images/{group:04}/{name}.png"][0]
        path = ROOT / "images" / (sha + ".png")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        with Image.open(path) as im:
            assert im.size == (512, 512)
            pixels[y : y + 512, x : x + 512] = np.array(im.convert("RGB"))
    Image.fromarray(pixels).save(output, compress_level=1)
    with Image.open(output) as restored:
        assert np.array_equal(np.array(restored), pixels)


def main():
    meta = json.loads((ROOT / "refs/paths.json").read_text())
    measure = cols(rows("model.csv"), "score")
    top = np.argsort(-measure, axis=1, kind="stable")[:, :2]
    gap = np.abs(np.take_along_axis(measure, top, axis=1).dot([1, -1]))
    order = np.argsort(gap, kind="stable").tolist()
    # Allocate each small block of adjacent margins across readers before shuffling.
    rng = random.Random(960332)
    tables = [[] for _ in range(3)]
    for j in range(0, 200, 3):
        readers = [0, 1, 2]
        rng.shuffle(readers)
        for group, reader in zip(order[j : j + 3], readers):
            tables[reader].append(group)
    key = []
    for i, table in enumerate(tables, 1):
        rng.shuffle(table)
        folder = ROOT / "blind" / f"r{i}"
        folder.mkdir(parents=True, exist_ok=True)
        names = [f"{k + 1:03}.png" for k in range(len(table))]
        (folder / "instructions.md").write_text(RUBRIC)
        (folder / "queue.txt").write_text("\n".join(names) + "\n")
        flip = [k % 2 for k in range(len(table))]
        rng.shuffle(flip)
        for g, name, invert in zip(table, names, flip):
            a, b = top[g][::-1] if invert else top[g]
            src = ["LR", "HR_" + "ABCD"[a], "HR_" + "ABCD"[b]]
            key.append([i, name, g + 1, src[1][-1], src[2][-1]])
    with (ROOT / "reader_key.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["reader", "panel", "group", "middle", "right"])
        w.writerows(key)
    for i, name, group, a, b in sorted(key, key=lambda v: v[1]):
        names = ["LR", "HR_" + a, "HR_" + b]
        output = ROOT / "blind" / f"r{i}" / name
        write_panel(output, meta, group, names, [(0, 0), (512, 0), (1024, 0)])
    print("Verified 200 panels of original RGB triplets.")


if __name__ == "__main__":
    main()
