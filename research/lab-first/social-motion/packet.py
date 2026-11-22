import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from view import frames


def main():
    rows = [
        r for r in json.loads(Path("items.json").read_text()) if r["split"] == "test"
    ]
    np.random.default_rng(2887).shuffle(rows)
    ids = [r["id"] for r in rows]
    root = Path("blind")
    root.mkdir(exist_ok=True)
    Path("mapping.json").write_text(json.dumps(ids))
    for j in range(0, len(rows), 5):
        sheet = Image.new("RGB", (1440, min(5, len(rows) - j) * 114), "white")
        draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(rows[j : j + 5]):
            draw.text((5, 114 * k), str(j + k + 1), fill="black", font_size=19)
            fr, _ = frames(r["id"], r["frames_used"], 12, (120, 90))
            for n, p in enumerate(fr):
                sheet.paste(Image.fromarray(p), (n * 120, 114 * k + 24))
        sheet.save(root / f"{j // 5 + 1:02}.png")


if __name__ == "__main__":
    main()
