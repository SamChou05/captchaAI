"""Render the blinded cable midpoint study from the original photographs."""

import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FRESH, read_source, seed

PROMPT = (
    "Each photograph contains a loose white cable. Cyan marks the beginning and "
    "orange marks the end of one continuous section of that cable. The two "
    "colored dashes show short segments of the intended section, pointing inward"
    " from their marked endpoints. Follow this section along the white cable "
    "through the crossings without changing strands. Choose a point on the cable"
    " roughly halfway along the length of the intended section. Use the photo's "
    "native coordinates, x increasing right and y down from its top-left, as "
    "shown on the rulers. Report one x,y point for each photo ID. Choose the "
    "middle along the curved cable, not the midpoint of the straight line "
    "between the marks."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory prepared with source.py")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    (out / "instructions.txt").write_text(PROMPT + "\n")
    ids = list(FRESH)
    random.Random(651398).shuffle(ids)
    for idx, k in enumerate(ids, 1):
        t = f"K{idx:03}"
        image, path = read_source(args.source, k)
        # CV2's original arrays are BGR; these scenes in practice are monochrome.
        pic = Image.fromarray(image[:, :, ::-1])
        w, h = pic.size
        outer = Image.new("RGB", (w + 55, h + 38), "white")
        left = 44
        top = 29
        outer.paste(pic, (left, top))
        draw = ImageDraw.Draw(outer)
        for seq, color in [(path, "#00d9ff"), (path[::-1], "#ff9f22")]:
            stub = [(int(x) + left, int(y) + top) for x, y in seed(seq)]
            draw.line(stub, fill=color, width=4)
            x, y = stub[0]
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=2)
        font = ImageFont.load_default(size=12)
        for x in range(0, w, 10):
            tick = 7 if x % 50 == 0 else 3
            draw.line((left + x, top - tick, left + x, top - 1), fill="black")
            if x % 50 == 0:
                draw.text((left + x, 10), str(x), font=font, fill="black", anchor="mm")
        for y in range(0, h, 10):
            tick = 7 if y % 50 == 0 else 3
            draw.line((left - tick, top + y, left - 1, top + y), fill="black")
            if y % 50 == 0:
                draw.text(
                    (left - 10, top + y), str(y), font=font, fill="black", anchor="rm"
                )
        outer.save(out / (t + ".png"))


if __name__ == "__main__":
    main()
