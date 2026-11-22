from PIL import Image, ImageDraw
import json
from pathlib import Path

omit = {
    1,
    2,
    12,
    20,
    27,
    29,
    35,
    36,
    47,
    50,
    53,
    58,
    60,
    68,
    71,
    80,
    89,
    95,
    100,
    109,
    115,
    117,
    118,
    120,
    121,
    127,
    128,
    139,
    143,
    144,
    156,
    163,
    167,
    169,
    183,
    185,
    191,
    195,
}
pool = json.load(open("pool.json"))
names = [v for ix, v in enumerate(pool) if ix not in omit][:160]
assert len(names) == 160
group = [Path("../ALLSTIMULI") / (name + ".jpeg") for name in names]
mapping = {}
side = "u"
folder = Path("packet")
folder.mkdir(exist_ok=True)
for start in range(0, 160, 4):
    crop = Image.new("RGB", (1130, 858), "#f3f3f3")
    draw = ImageDraw.Draw(crop)
    for idx, path in enumerate(group[start : start + 4]):
        im = Image.open(path).convert("RGB")
        im.thumbnail((500, 355))
        w, h = im.size
        x0 = 565 * (idx % 2)
        y0 = 429 * (idx // 2)
        name = f"{side.upper()}{idx + start + 1:03}"
        mapping[name] = path.stem
        draw.text((x0 + 8, y0 + 1), name, fill="black", font_size=19)
        x = x0 + 39 + (500 - w) // 2
        y = y0 + 49 + (355 - h) // 2
        crop.paste(im, (x, y))
        for p in range(0, 101, 10):
            xp = x + (w - 1) * p // 100
            yp = y + (h - 1) * p // 100
            draw.line([(xp, y - 4), (xp, y - 1)], fill="#333333")
            draw.line([(x - 4, yp), (x - 1, yp)], fill="#333333")
            if p % 20 == 0:
                draw.text((xp - 5, y - 19), str(p), font_size=13, fill="black")
                draw.text((x - 31, yp - 8), str(p), font_size=13, fill="black")
    crop.save(folder / f"sheet{start // 4 + 1:02}.jpg", quality=90)

Path("map.json").write_text(json.dumps(mapping))
