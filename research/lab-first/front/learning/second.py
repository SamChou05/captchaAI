"""Build two blinded front-selection packets on narrow and ambiguous objects."""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def cells(rows, root, path, templates):
    path.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    for start in range(0, len(rows), 4):
        width = 210 if templates else 240
        cols = 5 if templates else 4
        sheet = Image.new("RGB", (cols * width, 965), "white")
        d = ImageDraw.Draw(sheet)
        for j, row in enumerate(rows[start : start + 4]):
            y = 240 * j
            d.text(
                (4, y),
                row["id"] + " " + row["category"].replace("_", " "),
                font=font,
                fill="black",
            )
            files = list(zip(["0", "1", "2", "3"], row["views"]))
            if templates:
                files.insert(0, ("example", templates[row["category"]]))
                d.line((width, y + 25, width, y + 200), fill="#888888", width=2)
            for col, (label, file) in enumerate(files):
                with Image.open(root / file) as image:
                    pic = image.convert("RGB")
                pic.thumbnail((180, 180))
                x = width * col
                sheet.paste(pic, (x + (width - 180) // 2, y + 25))
                d.text((x + width // 2 - 12, y + 209), label, font=font, fill="black")
        sheet.save(path / f"sheet{start // 4 + 1:02}.jpg", quality=96)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    dump = Path("second")
    items = json.loads((root / "manifest.json").read_text())
    extra = json.loads((root / "template_manifest.json").read_text())
    templates = json.loads((root / "templates.json").read_text())
    cells(items + extra, root, dump / "plain", {})
    cells(items, root, dump / "match", templates)
