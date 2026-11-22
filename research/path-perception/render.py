"""Rebuild the MIT observer sheets from the published wall segments."""

import argparse
import json
from pathlib import Path

import analyze
import numpy as np
import prepare
from PIL import Image, ImageDraw, ImageFont

PROMPT = (
    "Each picture has a green start dot just inside the edge of a maze. Trace the black passage "
    "leading inward from that dot. White lines are walls. The passage does not branch and eventually "
    "exits the maze. Which edge contains its exit? Return L (left), R (right), T (top) or B (bottom), "
    "judging the exit distinct from the start. The exit can be on the same edge as the start. "
    "Read only these instructions and assigned images. Use your vision to answer, without other "
    "tools for image analysis or help. Write one headerless CSV row per item, e.g. J001,T.\n"
)


def drawing(maze):
    width, offset = 16, 20
    im = Image.new("RGB", (360, 360), "black")
    draw = ImageDraw.Draw(im)
    for (x, y), (xx, yy) in maze[3]:
        coords = (
            offset + width * x,
            offset + width * (20 - yy),
            offset + width * xx,
            offset + width * (20 - y),
        )
        draw.line(coords, fill="white", width=2)
    cx, cy = prepare.route(maze)[0]
    x = offset + width * (cx + 0.5)
    y = offset + width * (cy + 0.5)
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(60, 240, 84))
    return im


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("directory", type=Path)
    arg.add_argument("output", type=Path)
    args = arg.parse_args()
    with np.load(args.directory / "study.npz", allow_pickle=False) as f:
        study = dict(f)
    chosen = analyze.packet(study)
    with prepare.metadata(args.directory) as archive:
        source = {}
        for name in archive.namelist():
            match = prepare.MAZE.search(name)
            if match:
                source[int(match[1])] = json.loads(archive.read(name))
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default(size=20)
    for i, (maze, _) in enumerate(chosen):
        if i % 4 == 0:
            sheet = Image.new("RGB", (736, 800), "white")
            draw = ImageDraw.Draw(sheet)
        col = (i % 2) * 368
        row = (i % 4 // 2) * 400
        draw.text(
            (col + 184, row + 15), f"J{i + 1:03}", anchor="mm", fill="black", font=font
        )
        sheet.paste(drawing(source[study["ids"][maze]]), (col + 4, row + 31))
        if i % 4 == 3:
            sheet.save(dest / f"sheet_{i // 4 + 1:02d}.png")
    (dest / "instructions.txt").write_text(PROMPT)


if __name__ == "__main__":
    main()
