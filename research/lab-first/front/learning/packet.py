"""Make blind sheets, each containing four independent front-view choices."""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path(sys.argv[1])
rows = json.loads((root / "manifest.json").read_text())
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
target = Path("blind")
target.mkdir(exist_ok=True)
for start in range(0, len(rows), 4):
    im = Image.new("RGB", (960, 1040), "white")
    pen = ImageDraw.Draw(im)
    for y, r in enumerate(rows[start : start + 4]):
        pen.text(
            (8, 260 * y + 6),
            r["id"] + "  " + r["category"].replace("_", " "),
            fill="black",
            font=font,
        )
        for j, file in enumerate(r["views"]):
            photo = Image.open(root / file).convert("RGB")
            photo.thumbnail((204, 204))
            im.paste(photo, (j * 240 + 17, y * 260 + 30))
            pen.text((j * 240 + 110, y * 260 + 231), str(j), font=font, fill="black")
    im.save(target / f"sheet{start // 4 + 1:02}.jpg", quality=97)
