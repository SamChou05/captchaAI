"""Prepare a masked-order, image-only replication packet on hard photos and controls."""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


def order(uid):
    return hashlib.sha256(("independent_reader" + uid).encode()).digest()


def prepare():
    labels = json.loads(Path("difficulty.json").read_text())["subsets"]
    cases = {uid for subset in labels.values() for uid in subset["ids"]}
    lookup = json.loads(Path("../map.json").read_text())
    controls = sorted(set(lookup) - cases, key=order)[: 64 - len(cases)]
    items = sorted(
        [*cases, *controls],
        key=lambda uid: hashlib.sha256(("present" + uid).encode()).digest(),
    )
    root = Path("packet")
    root.mkdir(exist_ok=True)
    for i in range(0, len(items), 2):
        sheet = Image.new("RGB", (820, 1120), "white")
        draw = ImageDraw.Draw(sheet)
        for j, uid in enumerate(items[i : i + 2]):
            with Image.open("../ALLSTIMULI/" + lookup[uid] + ".jpeg") as src:
                im = src.convert("RGB")
            im.thumbnail((740, 486))
            w, h = im.size
            x0, y0 = 42, 560 * j + 40
            draw.text((3, y0 - 35), str(i + j + 1), fill="black", font_size=19)
            sheet.paste(im, (x0, y0))
            for tick in range(0, 101, 10):
                dx = x0 + round(w * tick / 100)
                dy = y0 + round(h * tick / 100)
                draw.text(
                    (dx, y0 - 12), str(tick), anchor="mm", fill="black", font_size=13
                )
                draw.text(
                    (x0 - 12, dy), str(tick), anchor="mm", fill="black", font_size=13
                )
        sheet.save(root / f"{i // 2 + 1:02}.jpg", quality=95)
    Path("order.json").write_text(json.dumps(items) + "\n")


if __name__ == "__main__":
    prepare()
