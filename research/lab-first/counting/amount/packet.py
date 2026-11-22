"""Make sheets for a blind reader, each sharing an original description menu."""

import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
rows = list(map(json.loads, Path("labels.jsonl").read_text().splitlines()))
rng = random.Random(61498)
mapping = {}
for split, group in [
    ("a", "muse_b"),
    ("b", "imagen_d"),
    ("f", "dalle_3"),
    ("g", "muse_a"),
    ("h", "imagen_c"),
]:
    folder = Path("blind") / split
    folder.mkdir(parents=True, exist_ok=True)
    items = defaultdict(list)
    for r in rows:
        if r["model"] == group:
            items[r["question"]].append(r)
    menus = sorted(items)
    rng.shuffle(menus)
    sheet = 0
    number = 0
    for menu in menus:
        v = items[menu]
        rng.shuffle(v)
        for first in range(0, len(v), 8):
            trial = v[first : first + 8]
            sheet += 1
            canvas = Image.new("RGB", (1180, 880), "white")
            draw = ImageDraw.Draw(canvas)
            draw.multiline_text((10, 8), menu, font=font, fill="black", spacing=6)
            for j, row in enumerate(trial):
                number += 1
                label = f"{split.upper()}{number:03}"
                mapping[label] = row["id"]
                x = (j % 4) * 295 + 4
                y = 181 + j // 4 * 344
                im = Image.open(row["image_path"]).convert("RGB")
                im.thumbnail((284, 284))
                draw.text((x, y), label, font=font, fill="black")
                canvas.paste(im, (x, y + 31))
            canvas.save(folder / f"sheet{sheet:02}.jpg", quality=94)
    print(split, sheet, number)
Path("mapping.json").write_text(json.dumps(mapping))
