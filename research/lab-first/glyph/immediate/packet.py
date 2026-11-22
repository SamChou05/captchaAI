"""Generate independent pairs of standard reference and untouched full crop."""

import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from common import ROOT, groups, packet_order

FONT = Path(
    os.environ.get("REFERENCE_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc")
)
COUNT = 281
PER = 8
SIDE = 144
COLUMN = 2 * (SIDE + 12) + 8
ROW = SIDE + 34
INK = (0, 0, 0)
BACK = (225, 228, 230)
INSTRUCTIONS = """Each item shows a printed Chinese character on the LEFT and a candidate image on the RIGHT. Is the candidate written correctly as the printed character? Judge whether its strokes and components are correct. Missing, extra, malformed or misplaced strokes or components can be errors. Accept valid differences of typeface, handwriting, calligraphic style, color and background. Judge the intended character in the crop. Give your own best visual judgment.

Read sheet_01.png through sheet_36.png in order using view_image on each complete sheet. Each sheet contains up to eight independent pairs, numbered in row-major order (across, then down). The last sheet has one pair. Answer every item G001–G281. Use Y for written correctly, N for a structural error, or ? if unsure. Also record your subjective P(structural error) as an integer percentage 0–100. Values below 50 correspond to Y, above 50 to N, and 50 to ?. A rough probability is enough.

Save progressively to answers.csv here, one headerless row per item in order with ID, answer, probability of error. Example format G001,Y,15. Verify all 281 rows. Use only these instructions and the listed whole images. No files outside this packet, other sources, image analysis, other agents or feedback. Your tools may record and verify your own answers. Report your count, model if known, surrounding context and any deviations.
"""


def render(out, cards):
    # Keep one complete reference and one complete image crop per cell.
    sheet = Image.new("RGB", (2 * COLUMN, 26 + ROW * ((len(cards) + 1) // 2)), BACK)
    draw = ImageDraw.Draw(sheet)
    glyph = ImageFont.truetype(str(FONT), 124, index=0)
    assert glyph.getname() == ("Hiragino Sans GB", "W3")
    font = ImageFont.load_default(size=16)
    for col in (0, 1):
        for j, txt in enumerate(("Reference", "Candidate")):
            draw.text(
                (col * COLUMN + 10 + j * (SIDE + 10), 4), txt, font=font, fill=INK
            )
    missing = glyph.getmask("\U0010ffff")
    for offset, (uid, char, pic) in enumerate(cards):
        x = offset % 2 * COLUMN + 10
        y = offset // 2 * ROW + 24
        draw.text((x, y), uid, font=font, fill=INK)
        y += 23
        ref = Image.new("RGB", (SIDE, SIDE), "white")
        left, top, right, bottom = glyph.getbbox(char)
        assert 0 < right - left < SIDE and 0 < bottom - top < SIDE
        mask = glyph.getmask(char)
        assert bytes(mask) != bytes(missing) and mask.getbbox()
        ImageDraw.Draw(ref).text(
            ((SIDE - left - right) / 2, (SIDE - top - bottom) / 2),
            char,
            font=glyph,
            fill=INK,
        )
        sheet.paste(ref, (x, y))
        picture = ImageOps.contain(
            pic.convert("RGB"), (SIDE, SIDE), Image.Resampling.BICUBIC
        )
        x += SIDE + 10
        sheet.paste(
            picture, (x + (SIDE - picture.width) // 2, y + (SIDE - picture.height) // 2)
        )
    sheet.save(out)


def make():
    target = Path("packet")
    assert not target.exists(), "Generate in an empty scratch directory"
    temp = Path("packet.tmp")
    temp.mkdir(exist_ok=True)
    selected = [
        v[0] for _, v in sorted(groups().items(), key=lambda z: packet_order(z[0]))
    ]
    assert len(selected) == COUNT
    keys = {}
    hashes = {}
    for start in range(0, COUNT, PER):
        cards = []
        for k, m in enumerate(selected[start : start + PER], start + 1):
            uid = f"G{k:03d}"
            keys[uid] = m["sample_id"]
            with Image.open(ROOT / m["crop_path"]) as im:
                cards.append((uid, m["char"], im.copy()))
        name = f"sheet_{start // PER + 1:02d}.png"
        render(temp / name, cards)
        hashes[name] = hashlib.sha256((temp / name).read_bytes()).hexdigest()
    (temp / "instructions.txt").write_text(INSTRUCTIONS)
    Path("mapping.json").write_text(json.dumps(keys, indent=2) + "\n")
    Path("sheets.sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    temp.rename(target)
    print(len(keys), len(hashes))


def examples():
    sample = json.loads(Path("results/controls.json").read_text())["items"]["catch"]
    uid = {v: k for k, v in json.loads(Path("mapping.json").read_text()).items()}
    top = {v[0]["sample_id"]: v[0] for v in groups().values()}
    cards = []
    for item in sample:
        r = top[item]
        with Image.open(ROOT / r["crop_path"]) as im:
            cards.append((uid[item], r["char"], im.copy()))
    render(Path("pivotal.png"), cards)


if __name__ == "__main__":
    import sys

    if "--pivotal" in sys.argv:
        examples()
    else:
        make()
