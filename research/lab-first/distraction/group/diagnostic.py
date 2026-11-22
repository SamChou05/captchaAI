"""Render a blinded semantic audit of primary and secondary marked regions."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from inputs import ROOT, Data


def mark(im, mask, color):
    z = Image.fromarray(mask.astype(np.uint8) * 110).resize(
        im.size, Image.Resampling.NEAREST
    )
    overlay = Image.new("RGB", im.size, color)
    im.paste(overlay, mask=z)


def packet():
    d = Data(3)
    pool = np.array([i for i in d.eval if d.target[i].secondary.any()])
    chosen = np.random.default_rng(7031).choice(pool, size=96, replace=False)
    output = Path("audit")
    output.mkdir(exist_ok=True)
    Path("audit.json").write_text(json.dumps(chosen.tolist()))
    src = json.loads((ROOT / "map.json").read_text())
    for j in range(0, len(chosen), 6):
        frame = Image.new("RGB", (1200, 620), "#eee9df")
        draw = ImageDraw.Draw(frame)
        for k, idx in enumerate(chosen[j : j + 6]):
            a = d.target[idx]
            photo = d.m["id"][idx]
            im = Image.open(ROOT / "ALLSTIMULI" / (src[photo] + ".jpeg")).convert("RGB")
            im.thumbnail((392, 280), Image.Resampling.LANCZOS)
            mark(im, a.primary, "#00ffff")
            mark(im, a.next_mask, "#ff00c0")
            x = 400 * (k % 3)
            y = 310 * (k // 3)
            draw.text((x + 4, y + 3), str(j + k + 1), fill="black", font_size=18)
            frame.paste(im, (x + (400 - im.width) // 2, y + 24))
        frame.save(output / f"{j // 6 + 1:02}.jpg", quality=95)


if __name__ == "__main__":
    packet()
