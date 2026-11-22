"""Build counterbalanced blind packets with six examples per quantity context."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt import OLD, get_panel, model_inputs

BASE = Path("exemplars")
FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 21)
KEYS = ["None", "A few", "Many"]


def sheet(ids, labels, menu, assets, header):
    out = Image.new("RGB", (1180, 840), "white")
    draw = ImageDraw.Draw(out)
    draw.multiline_text(
        (10, 8), header + "\n" + menu, font=FONT, fill="black", spacing=3
    )
    for i, (k, label) in enumerate(zip(ids, labels, strict=True)):
        pic = Image.open(assets[k]).convert("RGB")
        pic.thumbnail((282, 282))
        x, y = (i % 4) * 295 + 4, 155 + (i // 4) * 331
        draw.text((x, y), label, font=FONT, fill="black")
        out.paste(pic, (x, y + 32))
    return out


def main():
    with np.load("quantities.npz") as file:
        d = dict(file)
    idx = d["id"]
    assets = {}
    menus = {}
    for folder in [Path("."), Path("fresh"), Path("replica")]:
        for row in map(json.loads, (folder / "labels.jsonl").read_text().splitlines()):
            if row["family"] < 15:
                continue
            menu = row["question"]
            menus[row["family"]] = menu
            assets[row["id"]] = folder / row["image_path"]
    assert set(idx) == set(assets)
    gen = d["generator"]
    test = ~np.isin(gen, OLD)
    rng = np.random.default_rng(33071)
    can, ratings = get_panel(rng, d, test)
    _, p, models = model_inputs(d)
    entropy = -(p * np.log(p + 1e-12)).sum(1)
    baseline = models["numeric"].argmax(1)
    orientation = rng.permutation([0] * 4 + [1] * 4)
    order = rng.permutation(sorted(menus))
    keys = []
    for j, f in enumerate(order):
        ok = d["family"] == f
        refs = []
        for system in OLD:
            pool = np.flatnonzero(ok & (gen == system) & can.any(1))
            uncertain = pool[entropy[pool].argmax()]
            refs.extend([uncertain, rng.choice(pool[pool != uncertain])])
        refs = rng.permutation(refs)
        human = ratings[refs].argmax(1)
        machine = baseline[refs]
        selected = rng.permutation(np.flatnonzero(ok & test))
        names = [f"P{j + 1:02}_{v:02}" for v in range(1, len(selected) + 1)]
        for n, arm in enumerate(["a", "b"]):
            folder = BASE / arm
            folder.mkdir(exist_ok=True, parents=True)
            chosen = human if n == orientation[j] else machine
            labels = [KEYS[v] for v in chosen]
            image = sheet(
                idx[refs],
                labels,
                menus[f],
                assets,
                "Reference examples with earlier answers",
            )
            image.save(folder / f"{j + 1:02}_0.jpg", quality=94)
            for page, begin in enumerate(range(0, len(selected), 8), start=1):
                images = idx[selected[begin : begin + 8]]
                image = sheet(
                    images, names[begin : begin + 8], menus[f], assets, "New images"
                )
                image.save(folder / f"{j + 1:02}_{page}.jpg", quality=94)
        keys.append(
            {
                "family": int(f),
                "refs": idx[refs].tolist(),
                "human": human.tolist(),
                "machine": machine.tolist(),
                "human_arm": ["a", "b"][orientation[j]],
                "items": dict(zip(names, idx[selected])),
            }
        )
    fit_ids = np.unique(d["workers"][can]).tolist()
    (BASE / "key.json").write_text(
        json.dumps({"fit_ids": fit_ids, "keys": keys}, indent=2)
    )
    print(
        sum(sum(a != b for a, b in zip(v["human"], v["machine"])) for v in keys),
        "different exemplars",
    )


if __name__ == "__main__":
    main()
