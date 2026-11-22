"""Prepare same-question sheets for a blinded Codex observer, then freeze choices."""

import json
import sys
from collections import defaultdict

from PIL import Image

from pairs import INSTRUCTION, OPTIONS, ROOT, code, file, samples

CACHE = ROOT / "cache"


def records():
    grouped = defaultdict(lambda: defaultdict(list))
    for row in samples():
        grouped[row["prompt_id"]][row["model"]].append(row)
    rows = []
    for key, parts in sorted(grouped.items(), key=lambda item: code(str(item[0]))):
        choices = []
        for imgs in parts.values():
            subset = sorted(imgs, key=lambda r: r["id"])
            choices.extend(subset if subset[0]["kind"] == "color" else subset[:1])
        choices.sort(key=lambda r: code("display|" + r["id"]))
        rows.extend([choices[j : j + 7] for j in range(0, len(choices), 7)])
    return rows


def render():
    src = records()
    prompts = []
    for i in range(0, len(src), 4):
        batch = src[i : i + 4]
        sheet = Image.new("RGB", (7 * 244, 244 * len(batch)), (140, 140, 140))
        names = []
        for row, items in enumerate(batch):
            names.append(items[0]["first"] + " / " + items[0]["second"])
            for col, item in enumerate(items):
                with Image.open(file(item["key"])) as im:
                    tile = im.convert("RGB").resize(
                        (240, 240), Image.Resampling.LANCZOS
                    )
                    sheet.paste(tile, (244 * col, 244 * row))
        sheet.save(CACHE / f"sheet_{1 + i // 4:02d}.jpg", quality=96, subsampling=0)
        prompts.append(names)
    (CACHE / "reader.json").write_text(json.dumps(prompts))
    print(len(src), sum(len(r) for r in src), INSTRUCTION, OPTIONS)


def freeze():
    rows = records()
    answers = (ROOT / "reader.txt").read_text().split()
    assert len(rows) == len(answers)
    out = {}
    for g, vs in zip(rows, answers, strict=True):
        for item, v in zip(g, vs, strict=True):
            assert v in "ABCD" and item["id"] not in out
            out[item["id"]] = v
    return out


if __name__ == "__main__":
    if "--render" in sys.argv:
        render()
    else:
        print(len(freeze()))
