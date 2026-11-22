"""Reconstruct the five icon grids tested by Laursen et al. from the PDFs."""

import hashlib
import json
import random
import sys

from PIL import Image, ImageDraw, ImageFont

from prepare import WORK, fetch

SOURCES = [
    ("gui.pdf", "https://elenagarces.es/pdf_papers/laursen_PG2016_icon.pdf"),
    ("gui-supp.pdf", "https://www.lasselaursen.com/wp-content/uploads/2023/05/pg2016-supplemental.pdf"),
]
LABELS = [
    "Brightness",
    "Contrast",
    "Gaussian Blur",
    "Grayscale / Saturation",
    "Hue Effect / RGB Cycle / RGB Controls",
    "Solarize / Invert",
    "Threshold",
    "Trails",
    "Zoom",
]
# Figure 4, table rows counted from zero.
SETS = {0: "designer", 1: "comprehension", 3: "balanced_low", 5: "balanced_high", 7: "identifiability"}


def crop(page, bbox, size):
    import pymupdf

    scale = size[0] / (bbox[2] - bbox[0])
    pix = page.get_pixmap(clip=pymupdf.Rect(bbox), matrix=pymupdf.Matrix(scale, scale))
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples).resize(size)


def load_images():
    import pymupdf

    for name, url in SOURCES:
        fetch((url, WORK / name))
    paper = pymupdf.open(WORK / SOURCES[0][0])
    supp = pymupdf.open(WORK / SOURCES[1][0])
    wh = (320, 180)
    src = crop(supp[0], supp[0].get_image_info()[0]["bbox"], wh)
    dest = [crop(supp[2], info["bbox"], wh) for info in supp[2].get_image_info()]
    pg = paper[4]
    boxes = [v["bbox"] for v in pg.get_image_info() if v["width"] == 200]
    boxes.sort(key=lambda box: (round(box[1]), box[0]))
    assert len(boxes) == 72 and len(dest) == 9
    grids = {}
    for grid, name in SETS.items():
        icons = [crop(pg, b, (56, 56)) for b in boxes[grid * 9 : grid * 9 + 9]]
        # Undo uniform gray backgrounds added for highlighting in Figure 4.
        for tile in icons:
            background = tile.getpixel((0, 0))
            if background[0] > 160:
                tile.paste(tile.point([min(255, round(255 * v / c)) for c in background for v in range(256)]))
        grids[name] = icons
    return src, dest, grids


def run(render):
    WORK.mkdir(exist_ok=True)
    if render:
        src, dest, grids = load_images()
    panels = WORK / "gui"
    panels.mkdir(exist_ok=True)
    contents = {}
    # Same icon order across all 9 functions in one set (as in study).
    # All 9 cyclic offsets of the same fixed random permutation.
    orig = list(range(9))
    random.Random(2026).shuffle(orig)
    for name in SETS.values():
        for offset in range(9):
            order = orig[offset:] + orig[:offset]
            for i in range(9):
                key = hashlib.sha256(f"{name}_{offset}_{i}".encode()).hexdigest()[:16]
                contents[key] = dict(grid=name, target=i, offset=offset, key=order.index(i))
                if not render:
                    continue
                pic = Image.new("RGB", (672, 320), "white")
                pic.paste(src, (8, 0))
                pic.paste(dest[i], (344, 0))
                draw = ImageDraw.Draw(pic)
                font = ImageFont.load_default(size=16)
                draw.text((168, 192), "Original image", font=font, anchor="mm", fill="black")
                draw.text((504, 192), LABELS[i], font=font, anchor="mm", fill="black")
                for j, which in enumerate(order):
                    pic.paste(grids[name][which], (12 + 74 * j, 224))
                    draw.text(
                        (40 + 74 * j, 300),
                        "ABCDEFGHI"[j],
                        anchor="mm",
                        font=ImageFont.load_default(size=24),
                        fill="black",
                    )
                pic.save(panels / (key + ".png"), compress_level=1)
    (WORK / "gui.json").write_text(json.dumps(contents))


if __name__ == "__main__":
    run("--render" in sys.argv)
