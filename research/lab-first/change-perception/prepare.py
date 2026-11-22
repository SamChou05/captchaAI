"""Image/ROI manifest and item-blinded before/after sheets. No outcomes on sheets."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from collections import defaultdict


def records():
    rows = defaultdict(list)
    regions = pd.read_csv("roi.csv")
    for name, g in regions.groupby("first_image"):
        box = [
            (g.x - g.rad).min(),
            (g.y - g.rad).min(),
            (g.x + g.rad).max(),
            (g.y + g.rad).max(),
        ]
        rows["S"].append(
            dict(
                item=name,
                a="scegram/" + name,
                b="scegram/" + g.second_image.iloc[0],
                box=list(map(int, box)),
                easy=False,
            )
        )
    base = Path("AFFT Database")
    meta = pd.read_csv(base / "AFFT Database Info.csv").set_index("Image")
    cross = pd.read_csv("rmit_params.csv").set_index("Image")
    easy_names = ["0138W_E.jpg", "0163W_E.jpg", "0170W_E.jpg", "0179W_E.jpg"]
    data = pd.read_csv("rmit_trials.csv")
    for item, g in data.groupby("Image"):
        easy = item in easy_names
        if not easy:
            name = f"{int(item[:4]) - 128:04}W.jpg"
            assert cross.loc[name, "Correct"] == g.Correct.sum()
            assert abs(cross.loc[name, "RTAll"] - g["Response Time"].mean()) < 0.0001
        else:
            name = f"Easy{easy_names.index(item) + 1}W.jpg"
        m = meta.loc[name]
        box = [int(m.X), int(m.Y), int(m.Xmargin), int(m.Ymargin)]
        if easy:
            x, y = g.loc[g.Correct == 1, ["X", "Y"]].median()
            assert np.linalg.norm([x - 0.93 * m.Xcenter, y - 0.93 * m.Ycenter]) < 65
        folder = base / ("Easy Images" if easy else "All Images")
        rows["R"].append(
            dict(
                item=item,
                a=str(folder / name),
                b=str(folder / name.replace("W.", "WO.")),
                box=box,
                easy=easy,
            )
        )
    return rows


def pair(r, w=512):
    card = Image.new("RGB", (w * 2, w * 3 // 4))
    for n, k in enumerate(["a", "b"]):
        im = Image.open(r[k]).convert("RGB").resize((w, w * 3 // 4))
        box = np.array(r["box"]) * w / 1024
        ImageDraw.Draw(im).rectangle(box.tolist(), outline="#ff25e8", width=2)
        card.paste(im, (w * n, 0))
    return card


if __name__ == "__main__":
    rng = np.random.default_rng(882)
    items = []
    for study, rr in records().items():
        dest = Path("blind") / study
        dest.mkdir(parents=True, exist_ok=True)
        rng.shuffle(rr)
        for n, r in enumerate(rr):
            code = f"{study}{n + 1:02}"
            r.update(code=code, study=study)
            items.append(r)
            y = (n % 3) * 405
            if n % 3 == 0:
                sheet = Image.new(
                    "RGB", (1024, 405 * min(3, len(rr) - n)), color="white"
                )
            sheet.paste(pair(r), (0, y + 21))
            ImageDraw.Draw(sheet).text((4, y), code, fill="black", font_size=17)
            if n % 3 == 2 or n == len(rr) - 1:
                sheet.save(dest / f"sheet{n // 3 + 1:02}.jpg", quality=90)
    Path("manifest.json").write_text(json.dumps(items, indent=2) + "\n")
