"""Build two blinded reader packets with different visible information."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from video import read


def packet(rows, kind, seed):
    rng = np.random.default_rng(seed)
    keys = []
    folder = Path(kind)
    folder.mkdir(exist_ok=True)
    indices = rng.permutation(len(rows))
    for case in indices:
        row = rows[case]
        flip = bool(rng.integers(2))
        a, b = row["actions"][::-1] if flip else row["actions"]
        title = row["prompt"] if kind == "direct" else f"X = {a}.   Y = {b}."
        keys.append(
            dict(
                case=int(case),
                title=title,
                order=rng.permutation(4).tolist(),
                flip=flip,
            )
        )
    Path(kind + "-key.json").write_text(json.dumps(keys))
    tw, th, n = 146, 82, 9
    for i in range(0, len(keys), 2):
        page = keys[i : i + 2]
        height = 4 * th + 34
        out = folder / f"{1 + i // 2:02d}.jpg"
        if out.exists():
            continue
        if any(
            not Path(c["local"]).exists()
            for k in page
            for c in rows[k["case"]]["clips"]
        ):
            continue
        frame = Image.new("RGB", (n * tw + 27, len(page) * height), (226, 225, 218))
        d = ImageDraw.Draw(frame)
        for x, key in enumerate(page):
            top = x * height
            d.text(
                (3, top + 7),
                str(i + x + 1) + ". " + key["title"],
                font_size=16,
                fill="black",
            )
            row = rows[key["case"]]
            for ix, k in enumerate(key["order"]):
                path = Path(row["clips"][k]["local"])
                shots, _ = read(str(path.resolve().with_suffix("")), n, (tw, th))
                y = top + 34 + ix * th
                d.text((4, y + 30), "ABCD"[ix], font_size=18, fill="black")
                for j, v in enumerate(shots):
                    frame.paste(Image.fromarray(v), (27 + j * tw, y))
        frame.save(out, quality=91)


if __name__ == "__main__":
    rows = json.loads(Path("panel.json").read_text())
    packet(rows, "direct", 31586)
    packet(rows, "events", 31587)
