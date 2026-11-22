"""Render a marked photo and ask an independent observer for another edit suggestion."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def marker(im, x, y):
    d = ImageDraw.Draw(im)
    x = round(x * (im.width - 1))
    y = round(y * (im.height - 1))
    r = max(7, int(0.024 * min(im.width, im.height)))
    for radius, color in [(r, "black"), (r - 2, "#01ffff")]:
        d.ellipse(
            (x - radius, y - radius, x + radius, y + radius), outline=color, width=2
        )
    d.ellipse((x - 1, y - 1, x + 1, y + 1), fill="#01ffff")


def rows():
    names = json.loads((ROOT / "map.json").read_text())
    marks = dict(np.load(ROOT / "marks.npz"))
    for name, set_id in [("train", 1), ("test", 3)]:
        data = []
        for photo in sorted(names):
            eligible = np.flatnonzero(
                (marks["id"] == photo)
                & (marks["panel"] == set_id)
                & np.isfinite(marks["x"])
            )
            if len(eligible) == 0:
                continue
            best = min(
                eligible,
                key=lambda i: hashlib.sha256(f"edit-second-97/{i}".encode()).digest(),
            )
            data.append(
                dict(
                    id=int(best),
                    photo=photo,
                    path=str(Path("ALLSTIMULI") / (names[photo] + ".jpeg")),
                    cx=float(marks["x"][best]),
                    cy=float(marks["y"][best]),
                )
            )
        rng = np.random.default_rng(1214 + set_id)
        rng.shuffle(data)
        yield name, data


def prepare(name, data):
    Path(name).mkdir(exist_ok=True)
    Path(name + ".json").write_text(json.dumps(data))
    bw, bh = 398, 307
    for bottom in range(0, len(data), 6):
        panel = Image.new("RGB", (bw * 3, bh * 2), "#f4efed")
        d = ImageDraw.Draw(panel)
        for j, row in enumerate(data[bottom : bottom + 6]):
            im = Image.open(ROOT / row["path"]).convert("RGB")
            im.thumbnail((355, 246), Image.Resampling.LANCZOS)
            marker(im, row["cx"], row["cy"])
            a = (j % 3) * bw
            b = (j // 3) * bh
            x = a + 26 + (355 - im.width) // 2
            y = b + 48 + (246 - im.height) // 2
            d.text((a + 5, b + 1), str(bottom + j + 1), font_size=17, fill="black")
            panel.paste(im, (x, y))
            for n in range(0, 101, 10):
                gx = x + round((im.width - 1) * n / 100)
                gy = y + round((im.height - 1) * n / 100)
                d.line([(gx, y), (gx, y - 5)], fill="black")
                d.line([(x, gy), (x - 6, gy)], fill="black")
                if n % 20 == 0:
                    d.text((gx - 6, y - 17), str(n), font_size=10, fill="black")
                    d.text((x - 24, gy - 6), str(n), font_size=10, fill="black")
        panel.save(Path(name) / f"{1 + bottom // 6:02}.jpg", quality=92)
    print(name, len(data), flush=True)
    text = f"""This is a blinded photo-editing study. Each photo has a cyan ring marking one place that a particular viewer wanted a professional photo editor to remove or tone down. Based on that clue, which OTHER region would the same viewer also want to remove or tone down? Preserve the main subject. Select a genuinely distinct region, giving one best guess even when you suspect the viewer wants only the marked change. The other region can be a similar object or another kind of distraction. Choose a point firmly inside that additional region. Supply confidence that there is a second desired change with 0 = probably no additional edit, 1 = maybe, 2 = likely.

Read only {Path(name).resolve()}/01.jpg through {(len(data) + 5) // 6:02}.jpg, as full sheets via view_image. Each sheet has six photos in reading order, except possibly the last. Use the 0–100 tick marks for each photo’s coordinates, with x increasing right and y down. Write {len(data)} lines in {Path(name).resolve()}/answers.csv, one per photo in displayed order, headerless ID,x,y,c. Example 1,23,67,1. IDs are 1 through {len(data)}. Verify all IDs and values. Use only these sheets and instructions, no other files, processing, metadata or outside sources. No identifying people. Public research photos; response is a suggestion, with no other viewer marks visible.
"""
    (Path(name) / "instructions.txt").write_text(text)


if __name__ == "__main__":
    for name, items in rows():
        prepare(name, items)
