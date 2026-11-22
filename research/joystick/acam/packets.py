"""Regenerate the anonymized reader packets from decoded frame counts."""

import argparse
import json
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from cohort import sample, table

HERE = Path(__file__).parent
WIDTH, HEIGHT = 240, 135
ROW_HEIGHT = 2 * HEIGHT + 48


def render(path, count):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    indices = {round(j * (count - 1) / 7) for j in range(8)}
    thumbs = []
    try:
        for k in range(count):
            if not cap.grab():
                raise ValueError(f"Missing frame {k} in {path}")
            if k in indices:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Invalid frame {k} in {path}")
                h, w = frame.shape[:2]
                ratio = min(WIDTH / w, HEIGHT / h)
                im = cv2.resize(
                    frame,
                    (int(w * ratio), int(h * ratio)),
                    interpolation=cv2.INTER_AREA,
                )
                thumbs.append(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    return thumbs


def packet(directory, questions, meta, ids, dest, name):
    dest.mkdir(exist_ok=True, parents=True)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default(size=17)
    for j, i in enumerate(ids):
        row = questions[i]
        if j % 4 == 0:
            sheet = Image.new("RGB", (4 * WIDTH, 4 * ROW_HEIGHT), "white")
            draw = ImageDraw.Draw(sheet)
        y = ROW_HEIGHT * (j % 4)
        draw.text(
            (5, y + 1), f"Q{j+1:02d}   " + row["question"], fill="black", font=font
        )
        options = "     ".join(k + ". " + v for k, v in row["options"].items())
        draw.text((5, y + 23), options, fill="black", font=font)
        for m, thumb in enumerate(render(directory / row["image"], meta[i]["nframes"])):
            sheet.paste(thumb, ((m % 4) * WIDTH, y + 48 + (m // 4) * HEIGHT))
        if j % 4 == 3 or j + 1 == len(ids):
            sheet.save(dest / f"sheet_{j//4+1:02d}.jpg", quality=88)
    (dest / "instructions.txt").write_bytes((HERE / f"{name}_prompt.txt").read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    items = table(args.directory / "syn_video_test.jsonl")
    metadata = table(args.directory / "flow.jsonl")
    for name, ids in [
        ("reader", sample(items)),
        ("hybrid", json.loads((HERE / "hybrid_key.json").read_text())),
    ]:
        packet(args.directory, items, metadata, ids, args.output / name, name)
