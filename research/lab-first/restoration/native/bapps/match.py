"""Recover DIV2K source photos by exact pixel comparison, ignoring non-unique matches."""

import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import ahocorasick
import numpy as np
from PIL import Image

ref = np.load("ref.npy")
index = defaultdict(list)
for i, patch in enumerate(ref):
    row = np.ptp(patch, axis=1).max(axis=1).argmax()
    if np.ptp(patch[row], axis=0).max() < 2:
        continue
    key = patch[row, :].tobytes().decode("latin-1")
    index[key].append((i, int(row)))
automaton = ahocorasick.Automaton()
for key, vals in index.items():
    automaton.add_word(key, vals)
automaton.make_automaton()
matches = [set() for _ in ref]
with zipfile.ZipFile("valid.zip") as source:
    for j, name in enumerate(sorted(source.namelist())):
        if not re.search(r"\d{4}\.png$", name):
            continue
        root = int(Path(name).stem)
        photo = np.asarray(Image.open(io.BytesIO(source.read(name))).convert("RGB"))
        for pos, vals in automaton.iter(photo.tobytes().decode("latin-1")):
            start = pos + 1 - 64 * 3
            if start % 3:
                continue
            y, x = divmod(start // 3, photo.shape[1])
            for i, row in vals:
                yy = y - row
                if yy >= 0 and np.array_equal(ref[i], photo[yy : yy + 64, x : x + 64]):
                    matches[i].add((root, yy, x))
        if j % 10 == 0:
            print(j, sum(map(bool, matches)), flush=True)
rows = np.array(
    [min(s) if len({v[0] for v in s}) == 1 else (-1, -1, -1) for s in matches]
)
print(
    "mapped", sum(rows[:, 0] > 0), "distinct", len(set(rows[:, 0]) - {-1}), flush=True
)
np.save("mapped.npy", rows)
