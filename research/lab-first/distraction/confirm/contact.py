import json, hashlib
from pathlib import Path
import numpy as np
from marks import records
from PIL import Image, ImageDraw

# Run in parent directory.
oldmap = set(json.load(open("map.json")).values())
all_candidates = json.load(open("candidates.json"))
omit = {
    16,
    55,
    59,
    64,
    85,
    88,
    89,
    91,
    108,
    109,
    131,
    144,
    166,
    177,
    187,
    195,
    196,
    197,
    211,
    217,
    218,
    220,
    223,
    226,
    233,
    235,
    240,
    250,
    255,
    260,
    262,
    265,
    267,
    272,
    278,
    280,
    282,
}
high = [
    Path(s).stem
    for j, s in enumerate(all_candidates)
    if j not in omit and Path(s).stem not in oldmap
]
allhigh = {Path(p).stem for p in all_candidates}
pool = {s.stem for s in Path("ALLSTIMULI").glob("*.jpeg")} - allhigh
rows, _ = records()
names = {r["photo"] for r in rows if r["wave"] == 2 and not r["returning"]}
assert set(high) <= names and not pool & names
original = np.load("marks.npz")
assignment = dict(zip(original["worker"], original["panel"]))
for r in rows:
    if r["wave"] == 2 and not r["returning"]:
        assignment.setdefault(r["worker"], 1)
# Balance first-wave donors, independently of the later panels and ratings.
workers = sorted({r["worker"] for r in rows if r["wave"] == 1})
cols = sorted(pool)
mat = np.zeros((len(workers), len(cols)))
for r in rows:
    if r["photo"] in pool and r["wave"] == 1:
        mat[workers.index(r["worker"]), cols.index(r["photo"])] += 1
n = np.zeros((2, len(cols)))
choice = np.zeros(len(workers), int)
for i in np.argsort(-mat.sum(1)):
    g = (n @ mat[i]).argmin()
    n[g] += mat[i]
    choice[i] = g
qual = {cols[i] for i in np.flatnonzero(n.min(0) >= 3)}
for w, g in zip(workers, choice):
    assignment[w] = int(g) + 4
counts = {name: [0] * 3 for name in high}
for r in rows:
    if r["photo"] in counts and r["wave"] == 2 and not r["returning"]:
        counts[r["photo"]][int(assignment[r["worker"]]) - 1] += 1
# Eval needs at least one person per panel, review pool is the other two panels.
high = [x for x in high if min(counts[x]) >= 1 and sum(counts[x]) - max(counts[x]) >= 3]
order = lambda s: hashlib.sha256(
    ("independent-photo-confirmation-" + s).encode()
).digest()
low = sorted(qual, key=order)
print(len(high), len(low))
groups = {"high": sorted(high, key=order), "low": low}
Path("confirm/photos.json").write_text(json.dumps(groups))
Path("confirm/assignment.json").write_text(
    json.dumps({str(k): int(v) for k, v in assignment.items()})
)
for phase, photos in groups.items():
    sheet = Image.new("RGB", (1000, 1200), "white")
    draw = ImageDraw.Draw(sheet)
    for j, name in enumerate(photos[:120]):
        im = Image.open("ALLSTIMULI/" + name + ".jpeg")
        im.thumbnail((98, 73))
        x = j % 10 * 100
        y = j // 10 * 96
        sheet.paste(im, (x, y))
        draw.text((x, y + 73), str(j), fill="black", font_size=15)
    sheet.save(f"confirm/{phase}.jpg")
