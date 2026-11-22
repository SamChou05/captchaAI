"""Build independently shuffled four-way comparisons from frozen repair renders."""

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

ARMS = ("input", "human", "pal", "qwen")
SEEDS = (804593, 299701)
LETTERS = "ABCD"
INSTRUCTIONS = """For each of 58 scenes, compare the four versions A, B, C and D. Which version looks best overall, with the fewest visible defects? Pay attention to differences in shapes, edges, texture, lighting and whether details fit their surroundings. Judge the quality of the pictured scene on its own terms. An unusual subject or a feature shared by all four gives no reason to favor any one version. Avoid guessing the intended scene or how the versions were made. Rank all four from best to worst. Tie versions when their visible quality is indistinguishable, including a four-way tie. Use only visible differences in the pictures.

Inspect scene_01.png through scene_58.png in order using view_image on each whole image, one or two at a time. The four panels are A top left, B top right, C bottom left, D bottom right. Save a headerless rankings.txt in this folder, one line per scene in order. Each line contains its two-digit number, a space, and a ranking that uses each of A B C D exactly once. Use > for better and = for tied. For example, 01 B=D>A>C means B and D are equally best, then A, then C. A=B=C=D is a valid ranking. Verify all 58 scene numbers and four letters per line.

Use only these instructions and these images. Use your own visual judgment, without image processing, metadata, other files, other people or models, browsing, or agents. Report how many scenes you completed, what context you saw and your model version if known.
"""


def assignment(sources, seed):
    rng = random.Random(seed)
    uids = sorted(sources)
    rng.shuffle(uids)
    orders = []
    # Each arm occupies each panel once per randomized block of four scenes.
    while len(orders) < len(uids):
        arms = list(ARMS)
        rng.shuffle(arms)
        shifts = list(range(4))
        rng.shuffle(shifts)
        positions = list(range(4))
        rng.shuffle(positions)
        orders.extend([[arms[(j + s) % 4] for j in positions] for s in shifts])
    return {
        f"{i + 1:02d}": {"id": uid, "order": orders[i]} for i, uid in enumerate(uids)
    }


def panel(request):
    folder, number, row = request
    sheet = Image.new("RGB", (1032, 1092), (244, 244, 244))
    draw = ImageDraw.Draw(sheet)
    expected = []
    for idx, arm in enumerate(row["order"]):
        x = (idx % 2) * 520
        y = (idx // 2) * 550
        draw.text((x + 5, y + 2), LETTERS[idx], font_size=20, fill=(18, 18, 18))
        with Image.open(Path("corenders", row["id"], arm + ".png")) as im:
            assert im.size == (512, 512) and im.mode == "RGB"
            sheet.paste(im, (x, y + 30))
            expected.append(((x, y + 30, x + 512, y + 542), im.tobytes()))
    path = folder / f"scene_{number}.png"
    tmp = path.with_suffix(".tmp")
    sheet.save(tmp, format="PNG", compress_level=1)
    with Image.open(tmp) as check:
        assert not check.info
        for box, pixels in expected:
            assert check.crop(box).tobytes() == pixels
    tmp.replace(path)


def main(dest):
    sources = [
        json.loads(v)["id"] for v in Path("cotargets.jsonl").read_text().splitlines()
    ]
    assert len(set(sources)) == len(sources) == 58
    for uid in sources:
        with (
            Image.open(Path("coimages", uid + ".png")) as im,
            Image.open(Path("corenders", uid, "input.png")) as base,
        ):
            assert im.convert("RGB").resize((512, 512)).tobytes() == base.tobytes()
    for reader, seed in enumerate(SEEDS, 1):
        folder = dest / f"reader{reader}"
        folder.mkdir(parents=True, exist_ok=True)
        key = assignment(sources, seed)
        tasks = [(folder, num, row) for num, row in key.items()]
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(panel, tasks))
        (dest / f"key{reader}.json").write_text(json.dumps(key, indent=2) + "\n")
        (folder / "instructions.txt").write_text(INSTRUCTIONS)
        print(reader, len(key), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
