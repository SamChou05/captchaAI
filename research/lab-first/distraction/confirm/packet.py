from PIL import Image, ImageDraw
import hashlib, json
from pathlib import Path

picks = json.load(open("photos.json"))
omit = {
    "high": {12, 14, 23, 26, 32, 43, 46, 48, 55, 61, 63, 66, 68, 73},
    "low": {
        0,
        12,
        21,
        34,
        36,
        39,
        47,
        49,
        51,
        58,
        61,
        64,
        68,
        79,
        83,
        97,
        105,
        106,
        113,
        115,
    },
}
batch = {}
for key, seq in picks.items():
    chosen = [v for k, v in enumerate(seq) if k not in omit[key]][:80]
    assert len(chosen) == 80
    for name in chosen:
        batch[name] = key
order = lambda k: hashlib.sha256(("hide-state-" + k).encode()).digest()
group = [Path("../ALLSTIMULI") / (name + ".jpeg") for name in sorted(batch, key=order)]
mapping = {}
side = "r"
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
Path("strata.json").write_text(json.dumps({k: batch[v] for k, v in mapping.items()}))
