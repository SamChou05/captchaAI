from PIL import Image, ImageDraw
from pathlib import Path
import json, hashlib

paths = Path("ALLSTIMULI")
images = [
    p
    for p in sorted(paths.glob("*.jpeg"))
    if (Path("distractors_data/masks") / (p.stem + ".png")).exists()
]
images.sort(
    key=lambda p: hashlib.sha256(
        ("choose-before-labels-271:" + p.name).encode()
    ).hexdigest()
)
Path("candidates.json").write_text(json.dumps(list(map(str, images))))
# Remove possible children, intimate photos and text records after screening unmarked thumbnails.
omit = {
    16,
    55,
    59,
    64,
    85,
    88,
    89,
    91,
    108,
    109,
    131,
    144,
    166,
    177,
    187,
    195,
    196,
    197,
    211,
    217,
    218,
    220,
    223,
    226,
    233,
    235,
    240,
    250,
    255,
    260,
    262,
    265,
    267,
    272,
    278,
    280,
    282,
}
images = [p for j, p in enumerate(images) if j not in omit][:256]
mapping = {}
for side in ["a", "b"]:
    folder = Path("blind") / side
    folder.mkdir(parents=True, exist_ok=True)
    group = images[:128] if side == "a" else images[128:]
    for start in range(0, 128, 4):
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
    instr = f"""Each photo is unedited. Imagine pointing out something a professional photo editor could erase or tone down to improve it, while preserving its main subject. For each image give your single strongest suggestion and one distinct fallback. Locate a point firmly inside each region. You have only the original photo, with axis ticks OUTSIDE the photo showing 0–100 percent of width from left and height from top. Output integer percentage coordinates, plus one short phrase per item. Rate confidence 0 if you would leave the whole photo alone, 1 for an optional edit, 2 for a clear distraction. Always provide two best points even when unsure. If truly only one possible distraction, repeat the point and phrase.

View sheet01.jpg through sheet32.jpg sequentially using view_image, as whole sheets. Each sheet contains four photos in reading order. Write answers.csv in this directory. Use headerless CSV rows of eight fields: ID, primary x, primary y, fallback x, fallback y, confidence 0–2, primary phrase, fallback phrase. For example {side.upper()}001,14,68,75,51,2,loose cardboard,bright sign. Use no commas inside a phrase. Verify 128 sequential rows {side.upper()}001–{side.upper()}128 and bounds. Use only these instructions and the 32 complete sheets, no other files, image processing or sources. No identification or inferences about people. This is a blinded scientific annotation of photographic composition."""
    (folder / "instructions.txt").write_text(instr)
Path("map.json").write_text(json.dumps(mapping))
