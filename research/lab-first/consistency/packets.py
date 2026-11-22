"""Render anonymous five-image ranking questions for independent model readers."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import panel, rows, source

INSTRUCTION = (
    "Each row shows a reference image (first, labeled REF) and four candidates labeled A–D. "
    "Rank candidates from most visually consistent with the reference to least. "
    "Imagine each as a different panel in an illustrated series, with scene content allowed to change. "
    "Judge how well the subject or character design, scene details and visual style are preserved. "
    "Use your own judgment, one forced order (no ties). Use only the whole images in the {n} sheets "
    "here (viewer only, no image analysis), in order, one first response per row. "
    "Save answers.csv with header trial,ranking. Example P007,BADC means B most consistent, C least. "
    "Read all IDs once. Stay within this folder."
)


def files(q):
    return {q["ref_image"], *q["comp_images"]}


def partners(items):
    """Select disjoint panels from the same four storyboard drafts and reference seed."""
    rng = np.random.default_rng(7456)
    result = []
    for i, _ in panel(items):
        row = items[i]
        eligible = [
            k
            for k, v in enumerate(items)
            if v["folder"] == row["folder"]
            and v["ref_image"][0] == row["ref_image"][0]
            and not files(v) & files(row)
        ]
        if eligible:
            other = int(rng.choice(eligible))
            assert (
                [name[0] for name in row["comp_images"]]
                == [name[0] for name in items[other]["comp_images"]]
                == list("0123")
            )
            result.append((other, rng.permutation(4).tolist(), i))
    rng.shuffle(result)
    assert len(result) == 72
    return result


def make(src, target, extra):
    target.mkdir(exist_ok=True, parents=True)
    items = rows(src)
    choices = (
        partners(items) if extra else [(i, ordering, i) for i, ordering in panel(items)]
    )
    prefix = "S" if extra else "P"
    packets = 1 if extra else 3
    manifest = []
    with ZipFile(source(src, "images")) as z:
        for b, group in enumerate(np.array_split(np.arange(len(choices)), packets)):
            directory = target / f"packet{b + 1}"
            directory.mkdir(exist_ok=True)
            (directory / "instructions.txt").write_text(
                INSTRUCTION.format(n=18 if extra else 12)
            )
            for k in range(0, len(group), 4):
                picture = Image.new(
                    "RGB", (1150, 251 * min(4, len(group) - k)), "#faf6ec"
                )
                draw = ImageDraw.Draw(picture)
                for j, n in enumerate(group[k : k + 4]):
                    i, order, prior = choices[n]
                    item = items[i]
                    code = f"{prefix}{n + 1:03}"
                    manifest.append(
                        {"trial": code, "row": i, "order": order, "target": prior}
                    )
                    names = [item["ref_image"]] + [
                        item["comp_images"][t] for t in order
                    ]
                    for c, name in enumerate(names):
                        raw = z.read(f"images/{item['folder']}/{name}")
                        img = Image.open(io.BytesIO(raw)).convert("RGB")
                        img.thumbnail((218, 218), Image.Resampling.LANCZOS)
                        x = 5 + 230 * c
                        y = j * 251
                        picture.paste(
                            img,
                            (
                                x + (218 - img.width) // 2,
                                y + 25 + (218 - img.height) // 2,
                            ),
                        )
                        draw.text(
                            (x + 10, y + 2),
                            ["REF  " + code, *"ABCD"][c],
                            fill="black",
                            font_size=16,
                        )
                picture.save(directory / f"sheet_{k // 4 + 1:02}.jpg", quality=92)
    (target / "key.json").write_text(json.dumps(manifest))


def context(src, target):
    instructions = (
        "You are helping choose a draft for an illustrated series. Each numbered case has two rows: "
        "another scene above, and the target scene below. The first column of each row is a reference, "
        "and columns A, B and C are candidates. Both references belong to one draft. "
        "Each letter identifies the same candidate draft across the two rows. "
        "Rank A, B and C by visual consistency with the reference **in the target row** (bottom). "
        "You may use the top row to understand how the drafts portray the series. "
        "Scene content is allowed to change. Judge how well the subject or character design, scene details and visual style are preserved. "
        "Inspect the 36 sheets in order, one first choice per case, using only complete images and no image analysis. "
        "Save answers.csv with header trial,ranking, e.g. T001,BAC if B is most consistent and C least consistent. "
        "Use all three letters once, no ties, all 72 cases in order. Stay entirely within this folder."
    )
    data = rows(src)
    records = partners(data)
    rng = np.random.default_rng(716)
    rng.shuffle(records)
    root = target / "packet1"
    root.mkdir(parents=True, exist_ok=True)
    (root / "instructions.txt").write_text(instructions)
    manifest = []
    with ZipFile(source(src, "images")) as z:
        for k in range(0, len(records), 2):
            canvas = Image.new("RGB", (4 * 225, 4 * 246), "#faf6ec")
            draw = ImageDraw.Draw(canvas)
            for question, (previous, _, current) in enumerate(records[k : k + 2]):
                available = [
                    x for x in range(4) if int(data[current]["ref_image"][0]) != x
                ]
                order = rng.permutation(available).tolist()
                code = f"T{k + question + 1:03}"
                manifest.append({"trial": code, "row": current, "order": order})
                for pos, idx in enumerate((previous, current)):
                    row = data[idx]
                    files = [row["ref_image"], *(row["comp_images"][j] for j in order)]
                    top = (question * 2 + pos) * 246
                    caption = ["Other", "Target"][pos]
                    for j, file in enumerate(files):
                        image = Image.open(
                            io.BytesIO(z.read(f"images/{row['folder']}/{file}"))
                        ).convert("RGB")
                        image.thumbnail((216, 216), Image.Resampling.LANCZOS)
                        x = 4 + 225 * j
                        canvas.paste(
                            image,
                            (
                                x + (216 - image.width) // 2,
                                top + 25 + (216 - image.height) // 2,
                            ),
                        )
                        draw.text(
                            (x + 8, top + 3),
                            [code + "  " + caption + "  Ref", *"ABC"][j],
                            fill="black",
                            font_size=16,
                        )
            canvas.save(root / f"sheet_{k // 2 + 1:02}.jpg", quality=92)
    (target / "key.json").write_text(json.dumps(manifest))


def collect(root, out):
    answers = {}
    for path in sorted(root.glob("packet*/answers.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                assert row["trial"] not in answers
                answers[row["trial"]] = row["ranking"]
    manifest = json.loads((root / "key.json").read_text())
    assert len(answers) == len(manifest)
    include_target = manifest[0]["trial"].startswith("S")
    names = ["trial", "row", "order", "ranking"]
    if include_target:
        names.append("target")
    with out.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=names, extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        for row in manifest:
            ranking = answers[row["trial"]]
            assert sorted(ranking) == list("ABCD"[: len(row["order"])])
            w.writerow(
                {**row, "ranking": ranking, "order": "".join(map(str, row["order"]))}
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--context", action="store_true")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    if args.collect:
        collect(args.input, args.output)
    elif args.context:
        context(args.input, args.output)
    else:
        make(args.input, args.output, args.extra)
