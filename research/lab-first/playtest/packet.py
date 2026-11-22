"""Anonymized reconstructed starting boards, with no behavioral outcomes visible."""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from graph import board, root

order = lambda p: hashlib.sha256(("blind-game-91" + p.stem).encode()).digest()
dest = Path("packet")
dest.mkdir(exist_ok=True)
letters = "ABCDEFGHR"
mapping = {}
paths = sorted(root.glob("*.json"), key=order)
for start in range(0, len(paths), 4):
    im = Image.new("RGB", (900, 880), "white")
    draw = ImageDraw.Draw(im)
    for j, p in enumerate(paths[start : start + 4]):
        uid = f"P{start + j + 1:02}"
        mapping[uid] = p.stem
        f, s = board(p)
        left = 20 + 450 * (j % 2)
        top = 58 + 440 * (j // 2)
        draw.text((left, top - 36), uid, font_size=22, fill="#151515")
        for i in range(7):
            draw.line((left, top + i * 56, left + 336, top + i * 56), fill="#aaa")
            draw.line((left + i * 56, top, left + i * 56, top + 336), fill="#aaa")
        for i, ((vertical, pos, length), val) in enumerate(zip(f, s)):
            x, y = (pos, val) if vertical else (val, pos)
            w, h = (1, length) if vertical else (length, 1)
            box = [
                left + 56 * x + 2,
                top + 56 * y + 2,
                left + 56 * (x + w) - 2,
                top + 56 * (y + h) - 2,
            ]
            draw.rounded_rectangle(
                box, radius=7, fill="#cf2542" if i == 8 else "#467594"
            )
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            draw.text((cx - 7, cy - 14), letters[i], font_size=24, fill="white")
        draw.text(
            (left + 342, top + f[8][1] * 56 + 12), "EXIT", font_size=19, fill="#ab223c"
        )
    im.save(dest / f"sheet{start // 4 + 1:02}.jpg", quality=92)
Path("packet_map.json").write_text(json.dumps(mapping))
