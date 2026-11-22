"""Create blind panels for TPIPS source-preservation judgments."""

import hashlib
import json
import random
import tarfile
from pathlib import Path

from PIL import Image

root = Path(__file__).resolve().parent
with Path("tpips.tar").open("rb") as f:
    assert (
        hashlib.file_digest(f, "sha256").hexdigest()
        == "e1c68989eacd86d94be94d3c1ec768440c24e734efa558db295bb87d7100985f"
    )
rows = [json.loads(l) for l in Path("tpips.jsonl").read_text().splitlines()]
test = [x for x in rows if x.get("edit_type") == "enhancement"]
rest = [
    x
    for x in rows
    if x["task"] == "image_editing" and x.get("edit_type") != "enhancement"
]
selected = test + random.Random(224608).sample(rest, 16)
assert len(selected) == 29
(root / "labels.json").write_text(json.dumps(selected))
with tarfile.open("tpips.tar") as archive:
    for row in selected:
        for i in (0, 1, 2):
            name = row[f"p{i}_path"].removeprefix("data/2afc/")
            dest = root / "images" / f"{row['sample_id']}_{i}.png"
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(archive.extractfile(name).read())
for seed in (0, 1):
    out = root / f"blind{seed}"
    out.mkdir(exist_ok=True)
    order = selected.copy()
    rng = random.Random(526 + seed)
    rng.shuffle(order)
    questions = []
    key = []
    for j, row in enumerate(order):
        left = 1 + (
            (int(hashlib.sha1(row["sample_id"].encode()).hexdigest(), 16) + seed) % 2
        )
        images = []
        for i in [left, 0, 3 - left]:
            im = Image.open(root / "images" / f"{row['sample_id']}_{i}.png").convert(
                "RGB"
            )
            im.thumbnail((640, 640), Image.Resampling.LANCZOS)
            images.append(im)
        canvas = Image.new(
            "RGB",
            (sum(im.width for im in images) + 16, max(im.height for im in images)),
            (100, 100, 100),
        )
        start = 0
        for im in images:
            canvas.paste(im, (start, 0))
            start += im.width + 8
        ident = f"{j + 1:02}"
        canvas.save(out / f"{ident}.png")
        factors = [f["name"] for f in row["factors"]]
        rng.shuffle(factors)
        questions.append({"item": ident, "factors": factors})
        key.append(
            {"item": ident, "id": row["sample_id"], "left": left, "factors": factors}
        )
    (out / "questions.json").write_text(json.dumps(questions, indent=2))
    (root / f"key{seed}.json").write_text(json.dumps(key))
