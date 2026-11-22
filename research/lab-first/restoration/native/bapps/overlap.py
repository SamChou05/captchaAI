"""Find connected components of exact 8x8 or larger patch overlaps."""

from collections import Counter, defaultdict

import ahocorasick
import numpy as np

ref = np.load("ref.npy")
needles = defaultdict(list)
for i, p in enumerate(ref):
    for y in [0, 56]:
        for x in [0, 56]:
            tile = p[y : y + 8, x : x + 8]
            row = np.ptp(tile, axis=1).max(axis=1).argmax()
            if np.ptp(tile[row], axis=0).max() < 8:
                continue
            needles[tile[row].tobytes().decode("latin-1")].append((i, y, x, int(row)))
a = ahocorasick.Automaton()
for key, vals in needles.items():
    a.add_word(key, vals)
a.make_automaton()
parent = list(range(len(ref)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


for j, p in enumerate(ref):
    for pos, vals in a.iter(p.tobytes().decode("latin-1")):
        start = pos + 1 - 24
        if start % 3:
            continue
        Y, X = divmod(start // 3, 64)
        for i, y, x, row in vals:
            if i == j or find(i) == find(j):
                continue
            dy = Y - y - row
            dx = X - x
            y0 = max(-dy, 0)
            y1 = min(64 - dy, 64)
            x0 = max(-dx, 0)
            x1 = min(64 - dx, 64)
            if y1 - y0 < 8 or x1 - x0 < 8:
                continue
            if np.array_equal(
                ref[i, y0:y1, x0:x1], p[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            ):
                parent[find(i)] = find(j)
seen = {}
for i, p in enumerate(ref):
    key = p.tobytes()
    if key in seen:
        parent[find(i)] = find(seen[key])
    seen[key] = i
groups = [find(i) for i in range(len(ref))]
cnt = Counter(groups)
print(len(cnt), cnt.most_common(40))
np.save("overlap.npy", groups)
