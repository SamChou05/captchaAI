import hashlib
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

rows = sorted(
    map(json.loads, Path("manifest.jsonl").read_text().splitlines()),
    key=lambda x: hashlib.sha256(("packet|" + x["id"]).encode()).hexdigest(),
)
base = Path("blind")
base.mkdir(exist_ok=True)
Path("order.txt").write_text("".join(r["id"] + "\n" for r in rows))
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
for start in range(0, len(rows), 8):
    sheet = Image.new("RGB", (1152, 728), "white")
    draw = ImageDraw.Draw(sheet)
    for j, row in enumerate(rows[start : start + 8]):
        x = (j % 4) * 288
        y = j // 4 * 364
        source = Path("images") / (row["id"] + ".png")
        with Image.open(source) as im:
            im.thumbnail((262, 248))
            sheet.paste(im, (x, y + 108))
        block = textwrap.fill(str(start + j + 1) + " " + row["prompt"], width=34)
        options = "  ".join(str(i) + "." + w for i, w in enumerate(row["words"], 1))
        draw.multiline_text((x, y), block, font=font, fill="black", spacing=2)
        draw.multiline_text(
            (x, y + 55),
            textwrap.fill(options, width=33),
            font=font,
            fill="#4c33a0",
            spacing=2,
        )
    sheet.save(base / f"{start // 8 + 1:02d}.jpg", quality=94)
