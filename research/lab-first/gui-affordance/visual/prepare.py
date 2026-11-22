"""Select, mark and anonymize public Taperception screenshots by IDs alone."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SIZE = (288, 512)
STAGES = [
    {"train": 120, "eval": 0, "test": 200},
    {"train": 640, "eval": 250, "test": 700},
    {"train": 1600, "eval": 500, "test": 2029},
]
INSTRUCTIONS = """You are judging appearances on mobile app screenshots. Each sheet shows four independent screenshots, labeled left to right. The magenta outline marks the element to judge on each screen. Does this element look tappable? For each image estimate the chance, from 0 to 100, that a person seeing the screenshot would say Yes. Use 50 if genuinely unsure. Use only the pixels shown and your own judgment. Work in sheet number order and retain your first estimates. Give one CSV row per sheet, with the sheet number (1–80) and four integer percentages in left-to-right order, without a header or explanations.
"""


def select(manifest):
    groups = {s: [] for s in ("train", "eval", "test")}
    for line in manifest.read_text().splitlines():
        r = json.loads(line)
        w, h = r["frame_width"], r["frame_height"]
        l, t, right, bottom = r["bounds"]
        x0, y0 = max(0, l), max(0, t)
        x1, y1 = min(w, right), min(h, bottom)
        if x1 <= x0 or y1 <= y0:
            continue
        key = str(r["img_id"]) + "_" + str(r["object_id"])
        groups[r["split"]].append(
            {
                "key": key,
                "img_id": str(r["img_id"]),
                "object_id": str(r["object_id"]),
                "split": r["split"],
                "src": r["image_path"],
                "box": [x0 / w, y0 / h, x1 / w, y1 / h],
            }
        )

    def rank(record):
        return hashlib.sha256(("tap-vision-v1|" + record["key"]).encode()).hexdigest()

    # Collection began before the archive transfer finished. Preserve the
    # precise reader subset and GPU ordering, while selecting the final
    # sample entirely by IDs over the complete source.
    late_ids = set((ROOT / "late_screens.txt").read_text().splitlines())
    late = []
    for split, rows in groups.items():
        chosen = sorted(rows, key=rank)[: STAGES[-1][split]]
        groups[split] = [r for r in chosen if r["img_id"] not in late_ids]
        late.extend(r for r in chosen if r["img_id"] in late_ids)
    previous = Counter()
    for sizes in STAGES:
        subset = []
        for split, n in sizes.items():
            subset.extend(groups[split][previous[split] : n])
            previous[split] = n
        subset.sort(
            key=lambda row: hashlib.sha256(("order|" + row["key"]).encode()).hexdigest()
        )
        yield subset
    yield sorted(late, key=lambda row: (row["split"] != "test", rank(row)))


def mark(row):
    w, h = SIZE
    l, t, r, b = row["box"]
    bounds = (
        max(0, round(l * w) - 2),
        max(0, round(t * h) - 2),
        min(w - 1, round(r * w) + 1),
        min(h - 1, round(b * h) + 1),
    )
    src = Path(row.pop("src"))
    with Image.open(src) as im:
        image = im.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
    ImageDraw.Draw(image).rectangle(bounds, outline=(255, 0, 176), width=2)
    path = ROOT / "cache" / "marked" / (row["key"] + ".png")
    tmp = path.with_suffix(".tmp.png")
    image.save(tmp, compress_level=1)
    tmp.replace(path)
    row["path"] = str(path.relative_to(ROOT))
    row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


def make_blind(rows):
    assert len(rows) == 320
    dest = ROOT / "blind"
    dest.mkdir(exist_ok=True)
    keys = []
    w, h = SIZE
    font = ImageFont.load_default(size=17)
    for i in range(0, len(rows), 4):
        sheet = Image.new("RGB", (4 * w + 24, h + 26), (242, 242, 242))
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(rows[i : i + 4]):
            label = f"P{i + j + 1:03}"
            x = (w + 8) * j
            draw.text((x + 5, 3), label, font=font, fill="black")
            with Image.open(ROOT / row["path"]) as im:
                sheet.paste(im, (x, 26))
            keys.append(
                {
                    "id": label,
                    "sheet": i // 4 + 1,
                    "column": j + 1,
                    "key": row["key"],
                    "img_id": row["img_id"],
                    "object_id": row["object_id"],
                }
            )
        sheet.save(dest / f"sheet_{i // 4 + 1:02}.png", compress_level=1)
    (dest / "instructions.txt").write_text(INSTRUCTIONS)
    save(ROOT / "blind_key.jsonl", keys)


def save(path, records):
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r) + "\n" for r in records))
    temp.replace(path)


def main(args):
    (ROOT / "cache" / "marked").mkdir(parents=True, exist_ok=True)
    all_rows = []
    for i, stage in enumerate(select(args.manifest)):
        for row in stage:
            mark(row)
        if i == 0:
            make_blind(stage)
        all_rows.extend(stage)
        save(ROOT / "index.jsonl", all_rows)
        print(f"stage={i + 1}", Counter(r["split"] for r in all_rows), flush=True)
    assert len({r["key"] for r in all_rows}) == len(all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest", type=Path, default=ROOT.parent / "data" / "manifest.jsonl"
    )
    main(p.parse_args())
