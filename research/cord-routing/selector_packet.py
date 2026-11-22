"""Render candidate routes on the same cord photo for blinded visual review."""

import argparse
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import diverse
from common import FRESH, get, lookup

PROMPT = (
    "These panels show the same white cord. Each colored line proposes a route from "
    "the green ring to the red ring. The color changes from teal to orange as it follows "
    "the route. Which route follows this section of cord most faithfully through crossings "
    "without switching strands, skipping loops or tracing them twice? Choose one panel "
    "A, B, C or D. Report the closest match even if no option is perfect."
)


def render(image, paths):
    points = np.vstack(paths)
    low = np.floor(points.min(axis=0)).astype(int) - 30
    high = np.ceil(points.max(axis=0)).astype(int) + 30
    size = tuple(high - low)
    scale = min(400 / size[0], 360 / size[1])
    scaled = tuple(round(v * scale) for v in size)
    photo = Image.fromarray(image).convert("L").crop((*low, *high))
    photo = photo.resize(scaled, Image.Resampling.LANCZOS).convert("RGB")
    stride = (scaled[0] + 8, scaled[1] + 32)
    grid = Image.new(
        "RGB",
        (2 * stride[0], stride[1] * (1 if len(paths) < 3 else 2)),
        (241, 239, 233),
    )
    for j, path in enumerate(paths):
        layer = photo.copy()
        draw = ImageDraw.Draw(layer, "RGBA")
        pts = (path - low) * scale
        progress = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        for i in range(len(pts) - 1):
            t = progress[i] / progress[-1]
            start = (22, 212, 238)
            end = (252, 149, 46)
            color = tuple(round((1 - t) * x + t * y) for x, y in zip(start, end)) + (
                185,
            )
            draw.line([tuple(pts[i]), tuple(pts[i + 1])], fill=color, width=3)
        for (x, y), color in [(pts[0], "#5bf263"), (pts[-1], "#ff5472")]:
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=2)
        x, y = j % 2 * stride[0] + 4, j // 2 * stride[1] + 4
        grid.paste(layer, (x, y + 24))
        ImageDraw.Draw(grid).text((x, y), "ABCD"[j], fill="#212121", font_size=17)
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pinned HANDLOOM source directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ["HANDLOOM_SOURCE"] = str(args.source)

    groups = [[], [], []]
    sample = random.Random(854)
    for i in sample.sample(range(110), 110):
        options = diverse(lookup(i, "fwd"), lookup(i, "back"))
        if len(options) == 1:
            continue
        order = sample.sample(range(len(options)), len(options))
        image, _ = get(i)
        pic = render(image, [options[k]["path"] for k in order])
        batch = 2 if i in FRESH else int(len(groups[0]) > len(groups[1]))
        dest = args.output / f"group{batch}"
        dest.mkdir(parents=True, exist_ok=True)
        name = f"C{batch}{len(groups[batch]) + 1:02}"
        pic.save(dest / (name + ".png"))
        groups[batch].append((name, i, "".join(map(str, order))))
    with (args.output / "key.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["trial", "record", "order"])
        for batch, rows in enumerate(groups):
            writer.writerows(rows)
            (args.output / f"group{batch}" / "instructions.txt").write_text(
                PROMPT + "\n"
            )
    print([len(g) for g in groups])


if __name__ == "__main__":
    main()
