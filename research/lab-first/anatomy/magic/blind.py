"""Build two random-order blind packets from the locked roster; no labels."""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from panel import render

TEXT = """Do the generated human hands contain a structural drawing error? Look for an unnatural number of fingers, malformed or merged fingers, or impossible joints. Allow occlusion, perspective and style. Each item has the overview on the left and up to four enlarged details of the same image on the right. Judge whether ANY visible human hand in the overview or its details has an error. Give P(error) as an integer from 0 to 100. Use your own visual judgment and give a probability even if uncertain. Save headerless answers.csv as id,probability, one row per test, in order. Read each complete sheet directly with view_image. Use only this packet; no other files, other agents, feedback, outside sources, code or processing to decide. You may use commands only for saving and verifying your answers. Report model and deviations, if any.
"""


def compact(rows):
    dest = Path("blind/compact")
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(rows), 16):
        sheet = Image.new("RGB", (960, 2096), "white")
        pen = ImageDraw.Draw(sheet)
        for j, row in enumerate(rows[i : i + 16]):
            x, y = j % 2 * 480, j // 2 * 262
            pen.text(
                (x + 4, y),
                row["id"],
                font=ImageFont.load_default(size=17),
                fill="black",
            )
            sheet.paste(
                render(row).resize((480, 240), Image.Resampling.LANCZOS), (x, y + 22)
            )
        sheet.save(dest / f"own{i + 1}.jpg", quality=93)


def main():
    allrows = json.loads(Path("cohort.json").read_text())
    if "--compact" in sys.argv:
        return compact(allrows)
    for group, rows in [("a", allrows[:112]), ("b", allrows[112:])]:
        dest = Path("blind") / group
        dest.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(rows), 4):
            batch = rows[i : i + 4]
            im = Image.new("RGB", (768, 412 * len(batch)), "white")
            pen = ImageDraw.Draw(im)
            for j, r in enumerate(batch):
                pen.text(
                    (4, 412 * j),
                    r["id"],
                    fill="black",
                    font=ImageFont.load_default(size=20),
                )
                im.paste(render(r), (0, 412 * j + 28))
            im.save(dest / f"sheet{i // 4 + 1:02d}.png", compress_level=1)
        num = (len(rows) + 3) // 4
        (dest / "instructions.txt").write_text(
            TEXT
            + f"Read sheet01.png through sheet{num:02d}.png, {len(rows)} items {rows[0]['id']} through {rows[-1]['id']}.\n"
        )


if __name__ == "__main__":
    main()
