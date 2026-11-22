"""Render the original CoGen listener layout with one-digit response labels."""

import io
import json
import os
import random
import textwrap
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import resvg_py
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MANIFEST = Path(
    os.getenv("COGEN_MANIFEST", "/private/tmp/lab-first/cogen/manifest.jsonl")
)
SHAPES = Path(os.getenv("COGEN_SHAPES", HERE / ".work/shapes"))
LOCATIONS = [
    (x, y)
    for y, offset, n in [(0, 80, 3), (160, 0, 4), (320, 80, 3)]
    for x in range(offset, offset + n * 160, 160)
]
FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 21)
SEED = 309221


def items():
    msgs = [json.loads(l) for l in MANIFEST.read_text().splitlines()]
    assert len(msgs) == len({m["id"] for m in msgs})
    for m in msgs:
        assert len(m["listener_context"]) == len(set(m["listener_context"])) == 10
    return msgs


@lru_cache(maxsize=None)
def shape(name):
    raw = ET.fromstring((SHAPES / (name + ".svg")).read_bytes())
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": raw.attrib["viewBox"],
            "width": "130",
            "height": "130",
        },
    )
    for child in raw:
        if child.tag.rsplit("}", 1)[-1] == "polygon":
            attrs = {
                "points": child.attrib["points"],
                "fill": "#1C1C1C",
                "stroke": "#1C1C1C",
                "stroke-width": "2",
            }
            if "transform" in child.attrib:
                attrs["transform"] = child.attrib["transform"]
            ET.SubElement(svg, "polygon", attrs)
    assert len(svg) > 0
    png = resvg_py.svg_to_bytes(
        svg_string=ET.tostring(svg, encoding="unicode"),
        background="#FFFFFF",
        skip_system_fonts=True,
    )
    return Image.open(io.BytesIO(png)).convert("RGB")


def grid(context):
    im = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(im)
    for j, (name, (x, y)) in enumerate(zip(context, LOCATIONS, strict=True)):
        im.paste(shape(name), (x + 15, y + 2))
        draw.text((x + 80, y + 135), str(j), font=FONT, anchor="mt", fill="#343434")
    return im


INSTRUCTIONS = """You are the listener. Each quadrant is an independent round. Read the speaker's description and pick the single shape it describes from ten options. Each shape has its number printed immediately below it. Read sheets in filename order, then top left, top right, bottom left, bottom right. If unsure, make your best guess. Use view_image on each whole PNG, no image processing or outside files or other agents. Write answers.jsonl progressively in the same directory, one JSON object per line with exactly id (opaque string printed above the ten shapes) and choice (integer 0–9). Example {"id":"B000","choice":4}. questions.jsonl supplies the exact descriptions and sheet order. There are 64 rounds in this folder. Check order and range at the end."""


def packets():
    data = items()
    rng = random.Random(SEED)
    selected = list(range(128)) + rng.sample(range(512, 640), 64)
    rng.shuffle(selected)
    root = HERE / "blind"
    key = []
    for packet in range(3):
        directory = root / f"reader{packet + 1}"
        directory.mkdir(exist_ok=True, parents=True)
        (directory / "instructions.txt").write_text(INSTRUCTIONS + "\n")
        q = []
        for s in range(16):
            sheet = Image.new("RGB", (1300, 1170), "#DFDFDF")
            name = f"sheet_{s + 1:02}.png"
            for j in range(4):
                n = 64 * packet + 4 * s + j
                idx = selected[n]
                row = data[idx]
                anon = f"B{n:03}"
                panel = Image.new("RGB", (640, 575), "white")
                panel.paste(grid(row["listener_context"]), (0, 95))
                d = ImageDraw.Draw(panel)
                lines = textwrap.wrap(anon + "   " + row["utterance"], width=55)
                assert len(lines) <= 3
                d.multiline_text(
                    (12, 8), "\n".join(lines), fill="black", font=FONT, spacing=6
                )
                sheet.paste(panel, (5 + 650 * (j % 2), 5 + 585 * (j // 2)))
                q.append(
                    dict(id=anon, utterance=row["utterance"], sheet=name, quadrant=j)
                )
                key.append(
                    dict(id=row["id"], reader=packet + 1, blind_id=anon, index=idx)
                )
            sheet.save(directory / name)
        (directory / "questions.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in q)
        )
    (HERE / "packet-key.jsonl").write_text("".join(json.dumps(r) + "\n" for r in key))


if __name__ == "__main__":
    packets()
