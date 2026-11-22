"""Select a cohort without consulting the later screening decision or any mask content."""

from pathlib import Path
import hashlib, json
from PIL import Image, ImageDraw
import numpy as np
from marks import records


def select():
    rows, _ = records()
    photos = sorted(p.stem for p in Path("ALLSTIMULI").glob("*.jpeg"))
    # Membership is determined only using early response availability.
    users = sorted({r["worker"] for r in rows if r["wave"] == 1})
    matrix = np.zeros((len(users), len(photos)))
    for r in rows:
        if r["wave"] == 1 and r["photo"] in photos:
            matrix[users.index(r["worker"]), photos.index(r["photo"])] = 1
    total = np.zeros((2, len(photos)))
    part = {}
    for i in np.argsort(-matrix.sum(1)):
        idx = (total @ matrix[i]).argmin()
        total[idx] += matrix[i]
        part[str(users[i])] = int(idx) + 4
    enough = np.flatnonzero(total.min(0) >= 3)
    subset = [photos[i] for i in enough]
    subset.sort(
        key=lambda x: hashlib.sha256(
            ("first-wave-only-nov21-1392-" + x).encode()
        ).digest()
    )
    Path("unselected/pool.json").write_text(json.dumps(subset))
    Path("unselected/assignment.json").write_text(json.dumps(part))
    return subset


def preview(batch):
    for start in (0, 100):
        img = Image.new("RGB", (900, 900), "white")
        draw = ImageDraw.Draw(img)
        for j, name in enumerate(batch[start : start + 100]):
            im = Image.open("ALLSTIMULI/" + name + ".jpeg")
            im.thumbnail((87, 67))
            x = j % 10 * 90
            y = j // 10 * 90
            img.paste(im, (x, y))
            draw.text((x, y + 69), str(start + j), fill="black", font_size=14)
        img.save(f"unselected/p{start}.jpg")


if __name__ == "__main__":
    v = select()
    print(len(v))
    preview(v)
