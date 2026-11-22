"""Render answer-free boxed object pairs, following the source rater interface."""

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

QUESTIONS = {
    "mass": "Which object is heavier, including its contents?",
    "fragility": "Which object would break or get damaged more easily?",
    "deformability": "Which object needs less force to change shape without breaking?",
}
WIDTH = 255
HEIGHT = 150


def photo(k, info):
    item = info[str(k)]
    with Image.open(Path("images") / item["file"]) as im:
        assert list(im.size) == item["size"]
        pic = im.convert("RGB")
    pic.thumbnail((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    x, y, w, h = item["box"]
    sx, sy = pic.width / item["size"][0], pic.height / item["size"][1]
    ImageDraw.Draw(pic).rectangle(
        (x * sx, y * sy, (x + w) * sx, (y + h) * sy), outline="#34ff38", width=2
    )
    return pic


def build():
    labels = json.loads(Path("labels.json").read_text())
    info = json.loads(Path("images.json").read_text())
    folder = Path("blind")
    folder.mkdir(exist_ok=True)
    batch = []
    for row in labels:
        opt = [str(v) for v in row["ids"]]
        batch.append(
            {
                "key": row["case"],
                "concept": row["concept"],
                "ids": opt,
                "cats": [info[v]["cat"] for v in opt],
            }
        )
    Path("queries.json").write_text(json.dumps(batch))
    imgs = Path("boxed")
    imgs.mkdir(exist_ok=True)
    for k in info:
        photo(k, info).save(imgs / (k + ".png"))
    for i in range(0, len(batch), 8):
        rows = batch[i : i + 8]
        size = (WIDTH + 8) * 2
        sheet = Image.new(
            "RGB", (size * 2, math.ceil(len(rows) / 2) * (HEIGHT + 38)), color="#e6e4dc"
        )
        draw = ImageDraw.Draw(sheet)
        for j, ask in enumerate(rows):
            xx, yy = (j % 2) * size, (j // 2) * (HEIGHT + 38)
            draw.text(
                (xx + 3, yy + 1),
                str(ask["key"]) + ". " + QUESTIONS[ask["concept"]],
                font_size=14,
                fill="black",
            )
            for h, (k, cat) in enumerate(zip(ask["ids"], ask["cats"])):
                left = xx + h * (WIDTH + 5)
                pic = Image.open(imgs / (str(k) + ".png"))
                sheet.paste(pic, (left + (WIDTH - pic.width) // 2, yy + 17))
                draw.text((left + 4, yy + HEIGHT + 16), cat, font_size=15, fill="black")
        sheet.save(folder / f"sheet{i // 8 + 1:02d}.png")


if __name__ == "__main__":
    build()
