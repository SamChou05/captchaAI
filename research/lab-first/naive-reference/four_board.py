"""Render and score a model's direct read of the four-choice displays."""

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont


def main(score):
    key = []
    with ZipFile("sources/ET CRITICAL DISPLAYS.zip") as z:
        images = [s for s in z.namelist() if s.startswith("ET CRITICAL DISPLAYS/4-")]
        images.sort(key=lambda x: hashlib.sha256(z.read(x)).digest())
        assert len(images) == 8
        sheet = Image.new("RGB", (768, 1300), "white")
        draw = ImageDraw.Draw(sheet)
        for i, path in enumerate(images):
            _, color, shape = Path(path).stem.split("-")
            im = Image.open(BytesIO(z.read(path)))
            im.thumbnail((368, 280))
            x = (i % 2) * 384 + 8
            y = (i // 2) * 325
            sheet.paste(im, (x, y))
            draw.text(
                (x, y + 281),
                f"{i + 1}. Click on the {shape}",
                fill="black",
                font=ImageFont.load_default(size=20),
            )
            key.append(color)
    sheet.save("four_sheet.png")
    if score:
        scores = Path("four_model.txt").read_text().splitlines()
        hits = [a == b for a, b in zip(scores, key, strict=True)]
        print("identified", sum(hits), "of", len(hits))
        Path("results/four_model.json").write_text(
            json.dumps(dict(correct=sum(hits), n=len(key)))
        )


if __name__ == "__main__":
    main("score" in sys.argv)
