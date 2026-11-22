import hashlib, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
from prepare import convert
import av
from concurrent.futures import ThreadPoolExecutor


def key(text):
    return hashlib.sha256(("packet-" + text).encode()).hexdigest()


def sheets(folder, order):
    mapping = {}
    root = Path("blind") / folder
    root.mkdir(parents=True, exist_ok=True)
    for j in range(0, len(order), 4):
        target = root / f"sheet{j // 4 + 1:02}.jpg"
        items = order[j : j + 4]
        for p, row in enumerate(items):
            name = f"{folder.upper()}{j + p + 1:03}"
            mapping[name] = row["id"]
        if target.exists():
            continue
        if not all(Path("small", r["id"] + ".json").exists() for r in items):
            continue
        sheet = Image.new("RGB", (1440, len(items) * 155), "#181818")
        for p, row in enumerate(items):
            y = p * 155
            name = f"{folder.upper()}{j + p + 1:03}"
            ImageDraw.Draw(sheet).text((4, y), name, font_size=21, fill="white")
            with av.open("small/" + row["id"] + ".mp4") as reader:
                reader.streams.video[0].thread_count = 1
                for idx, frame in enumerate(reader.decode(video=0)):
                    if idx % 2:
                        continue
                    im = ImageOps.contain(frame.to_image(), (160, 126))
                    sheet.paste(
                        im,
                        (
                            idx // 2 * 160 + (160 - im.width) // 2,
                            y + 29 + (126 - im.height) // 2,
                        ),
                    )
        sheet.save(target, quality=91)
    return mapping


rows = [json.loads(l) for l in Path("data/manifest.jsonl").read_text().splitlines()]
pairorder = sorted({r["pair"] for r in rows}, key=key)
parts = {}
# Exactly 64 pairs per reader; random clip order in each reader packet.
for i, folder in enumerate("ab"):
    chosen = set(pairorder[i * 64 : i * 64 + 64])
    parts[folder] = sorted(
        (r for r in rows if r["pair"] in chosen), key=lambda r: key(r["id"])
    )
Path("small").mkdir(exist_ok=True)
with ThreadPoolExecutor(2) as pool:
    info = list(pool.map(convert, rows))
assert None not in info
mapping = {k: sheets(k, p) for k, p in parts.items()}
Path("readers.json").write_text(json.dumps(mapping))
Path("timings.json").write_text(json.dumps(info))
