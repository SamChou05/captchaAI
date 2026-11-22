"""Prepare randomized, outcome-free model inputs for the three-image decision."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from levels import order

TEXT = """Each numbered group is one independent question with three photographs, A (left), B (middle), C (right). Select the photo most different from the other two. Use your own judgment of similarity, which may depend on meaning or visual appearance. There is no prescribed feature. Make one choice even if uncertain. Inspect only the supplied sheets with view_image. No external sources, keys, feedback, image processing, assistance or code for deciding. Save ID and uppercase A, B or C to answers.csv in input order with no header (e.g. T001,A). Code may be used only to save and validate. Report completion and model identity if known."""


def images(row):
    return sorted(row["files"], key=order)


def main():
    rows = json.load(open("roster.json"))
    folder = Path("blind/compact")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "instructions.txt").write_text(
        "Read questions in numeric order, two trials per line. " + TEXT + "\n"
    )
    for i in range(0, len(rows), 24):
        sheet = Image.new("RGB", (978, 12 * 150), "white")
        pen = ImageDraw.Draw(sheet)
        for j, r in enumerate(rows[i : i + 24]):
            y = j // 2 * 150
            x = j % 2 * 489
            pen.text(
                (x, y + 60),
                str(i + j + 1),
                fill="black",
                font=ImageFont.load_default(size=20),
            )
            for k, name in enumerate(images(r)):
                with Image.open(Path("photos") / name) as im:
                    img = im.convert("RGB").resize(
                        (146, 146), Image.Resampling.BILINEAR
                    )
                sheet.paste(img, (x + 38 + 149 * k, y))
        sheet.save(folder / (str(i + 1) + ".jpg"), quality=92)


if __name__ == "__main__":
    main()
