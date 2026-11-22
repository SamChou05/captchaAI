"""Randomized two-candidate frame strips for an independent vision reader."""

import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from video import read


def create():
    rng = np.random.default_rng(63146)
    src = json.loads(Path("manifest.json").read_text())
    pairs = []
    for a, b in zip(src[::2], src[1::2]):
        assert a["prompt"] == b["prompt"]
        pairs.append((a, b) if rng.integers(2) else (b, a))
    rng.shuffle(pairs)
    path = Path("reader")
    path.mkdir(exist_ok=True)
    Path("order.json").write_text(
        json.dumps([[r["id"] for r in pair] for pair in pairs])
    )
    frame = 9
    w = 148
    h = 84
    box = 2 * h + 59
    for start in range(0, len(pairs), 3):
        data = pairs[start : start + 3]
        img = Image.new("RGB", (frame * w + 27, box * len(data)), "#eeebe3")
        draw = ImageDraw.Draw(img)
        for j, items in enumerate(data):
            top = j * box
            text = f"{start + j + 1}. {items[0]['prompt']}"
            lines = textwrap.wrap(text, width=147)
            draw.multiline_text(
                (4, top + 2),
                "\n".join(lines[:3]),
                font_size=15,
                spacing=1,
                fill="black",
            )
            for k, r in enumerate(items):
                y = top + 58 + k * h
                draw.text((3, y + 28), "AB"[k], font_size=20, fill="black")
                frames, _ = read(
                    str(Path(r["local"]).resolve().with_suffix("")), frame, (w, h)
                )
                for pos, pixel in enumerate(frames):
                    img.paste(Image.fromarray(pixel), (27 + pos * w, y))
        img.save(path / f"{1 + start // 3:02d}.jpg", quality=90)


if __name__ == "__main__":
    create()
