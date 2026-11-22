"""Render blinded questions for outcome coding and general realism comparison."""

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw


def extract(path):
    dest = Path("frames") / (path.stem + ".npy")
    if dest.exists():
        return
    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        stream.thread_count = 1
        indices = set(np.rint(np.linspace(0, stream.frames - 1, 17)).astype(int))
        frames = [
            np.asarray(f.to_image().resize((224, 126), Image.Resampling.BILINEAR))
            for i, f in enumerate(reader.decode(stream))
            if i in indices
        ]
    assert len(frames) == 17
    np.save(dest, np.stack(frames))


def read_event():
    with open("events.tsv") as f:
        return {int(a): (b, c) for a, b, c in csv.reader(f, delimiter="\t")}


def assignments():
    cases = json.loads(Path("cases.json").read_text())
    specs = read_event()
    outcome = []
    comparisons = []
    rng = np.random.default_rng(2201)
    # Outcome coder sees five videos from one setup and a neutral question.
    for i in range(len(cases) // 2):
        (real, a, b), (other, c, d) = cases[i * 2 : i * 2 + 2]
        assert real == other and len({a, b, c, d, real}) == 5
        if i in specs:
            group = [real, a, b, c, d]
            rng.shuffle(group)
            outcome.append({"ids": group, "question": specs[i][1], "scene": i})
        # One comparison between filmed and generated, one between generated outputs.
        for pair in [[a, b], [real, c]]:
            rng.shuffle(pair)
            comparisons.append({"ids": pair, "scene": i})
    rng.shuffle(outcome)
    rng.shuffle(comparisons)
    return {"outcome": outcome, "realism": comparisons}


def packet(mode, questions):
    folder = Path(mode)
    folder.mkdir(exist_ok=True)
    w, h = 140, 79
    n = len(questions[0]["ids"])
    per = 1 if n >= 5 else 4
    block = 26 + n * h
    for start in range(0, len(questions), per):
        batch = questions[start : start + per]
        sheet = Image.new("RGB", (32 + w * 9, len(batch) * block), "white")
        draw = ImageDraw.Draw(sheet)
        for j, item in enumerate(batch):
            y = j * block
            title = item.get("question", "Which video is more realistic?")
            draw.text(
                (4, y), str(start + j + 1) + ". " + title, font_size=19, fill="black"
            )
            for k, uid in enumerate(item["ids"]):
                top = y + 26 + k * h
                draw.text((4, top), chr(65 + k), font_size=18, fill="black")
                file = Path("frames") / f"{uid}.npy"
                clip = np.load(file if file.exists() else Path("..") / file)
                for t, index in enumerate(range(0, 17, 2)):
                    f = Image.fromarray(clip[index]).resize(
                        (w, h), Image.Resampling.LANCZOS
                    )
                    sheet.paste(f, (32 + t * w, top))
        sheet.save(folder / f"sheet{start // per + 1:02}.jpg", quality=90)
    Path(mode + ".json").write_text(json.dumps(questions, indent=2) + "\n")


if __name__ == "__main__":
    Path("frames").mkdir(exist_ok=True)
    all_files = sorted(Path("videos").glob("*.mp4"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(extract, all_files))
    if "--extended" in sys.argv:
        assert len(all_files) == 185
        outcome = json.loads(Path("outcome.json").read_text())
        packet("outcome", outcome)
        blind = [{**r, "question": "How realistic is each video?"} for r in outcome]
        packet("ratings", blind)
        refs = json.loads(Path("../order.json").read_text())
        visible = [
            {
                **r,
                "ids": [refs[r["scene"]], *r["ids"]],
                "question": "A is the reference. How realistic is each candidate?",
            }
            for r in outcome
        ]
        packet("reference", visible)
    else:
        assert len(all_files) == 295
        for mode, items in assignments().items():
            packet(mode, items)
