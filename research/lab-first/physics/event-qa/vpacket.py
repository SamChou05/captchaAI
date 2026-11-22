import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from video import read


def main():
    rows = json.loads(Path("vmanifest.json").read_text())
    items = sorted(rows, key=lambda x: x["id"])
    np.random.default_rng(33187).shuffle(items)
    mapping = {}
    dest = Path("packet")
    dest.mkdir(exist_ok=True)
    for begin in range(0, len(items), 6):
        pic = Image.new("RGB", (1512, 112 * min(6, len(items) - begin)), "white")
        draw = ImageDraw.Draw(pic)
        for j, item in enumerate(items[begin : begin + 6]):
            name = begin + j + 1
            mapping[name] = item["id"]
            frames, _ = read(
                str(Path(item["video"]).absolute().with_suffix("")), 12, (288, 192)
            )
            draw.text(
                (4, 112 * j),
                str(name) + ". " + item["rule"],
                font_size=20,
                fill="black",
            )
            for k, im in enumerate(frames):
                tile = Image.fromarray(im).resize((126, 84), Image.Resampling.LANCZOS)
                pic.paste(tile, (126 * k, 112 * j + 28))
        pic.save(dest / f"{begin // 6 + 1:02}.jpg", quality=90)
    Path("mapping.json").write_text(json.dumps(mapping))


if __name__ == "__main__":
    main()
