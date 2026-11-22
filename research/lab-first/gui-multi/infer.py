"""Offline inference. The actor sees only current pixels, goal and prior steps."""

import argparse
import io
import json
import math
import re
import time
import zipfile
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, generate, load
from PIL import Image, ImageDraw

from dataset import ARCHIVE, cohort, inside

MAX_PIXELS = 786432
FORMAT = "Return only [x,y], integers normalized from 0 to 1000 relative to the whole image, origin at top left."
ACTOR = (
    "What is the next single left click to advance this task? Aim for the center of a useful control. "
    + FORMAT
)
PROPOSE = (
    "A known reasonable next click is at the small magenta ring. Suggest one different useful next click to advance the same task from the current state. Choose a different control. "
    + FORMAT
)
CHECK = "The magenta ring marks a known reasonable next click. The cyan ring marks a proposed alternative. Would the cyan click also be a valid next step toward the goal in this state? Consider other ways to proceed. Reply only YES, NO, or UNSURE."


def read_image(z, key):
    im = Image.open(io.BytesIO(z.read("test_data/images/" + key))).convert("RGB")
    if im.width * im.height > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (im.width * im.height))
        im = im.resize(
            (round(im.width * scale), round(im.height * scale)),
            Image.Resampling.LANCZOS,
        )
    return im


def mark(im, point, color):
    x, y = point[0] * im.width, point[1] * im.height
    d = ImageDraw.Draw(im)
    d.ellipse((x - 12, y - 12, x + 12, y + 12), outline="black", width=1)
    d.ellipse((x - 11, y - 11, x + 11, y + 11), outline=color, width=3)


def parse_point(text):
    match = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]", text)
    if match and max(map(int, match.groups())) <= 1000:
        return [int(i) / 1000 for i in match.groups()]
    return None


def run(folder, phases, output, multi_only):
    model, proc = load(folder)
    model.eval()
    mx.random.seed(6315)
    start = time.monotonic()
    output = Path(output)
    existing = {}
    if output.exists():
        for line in output.read_text().splitlines():
            item = json.loads(line)
            existing[(item["id"], item["mode"])] = item["answer"]
    with zipfile.ZipFile(ARCHIVE) as z, output.open("a", buffering=1) as out:
        rows = cohort(z)
        if multi_only:
            rows = [r for r in rows if r["multi"]]
        for mode in phases:
            for count, row in enumerate(rows):
                key = row["id"]
                if (key, mode) in existing:
                    continue
                if mode == "propose" and not row["multi"]:
                    continue
                actor = existing.get((key, "actor"))
                if mode == "verify" and (actor is None or inside(actor, row["anchor"])):
                    continue
                im = read_image(z, key)
                if mode != "actor":
                    b = row["anchor"]
                    mark(im, [b[0] + b[2] / 2, b[1] + b[3] / 2], "magenta")
                if mode == "verify":
                    mark(im, actor, "cyan")
                if mode == "reference":
                    if not row["distinct"]:
                        continue
                    b = row["alt"][0]
                    mark(im, [b[0] + b[2] / 2, b[1] + b[3] / 2], "cyan")
                task = (
                    "Task: "
                    + str(row["goal"])
                    + "\nRecent completed steps:\n"
                    + "\n".join(map(str, row["history"]))
                    + "\n"
                )
                question = dict(
                    actor=ACTOR, propose=PROPOSE, verify=CHECK, reference=CHECK
                )[mode]
                prompt = apply_chat_template(
                    proc,
                    model.config,
                    task + question,
                    num_images=1,
                    enable_thinking=False,
                )
                response = generate(
                    model,
                    proc,
                    prompt,
                    image=[im],
                    max_tokens=24,
                    temperature=0,
                    enable_thinking=False,
                    verbose=False,
                ).text.strip()
                if mode in ["verify", "reference"]:
                    t = response.upper().strip(".")
                    result = t if t in ["YES", "NO", "UNSURE"] else None
                else:
                    result = parse_point(response)
                out.write(json.dumps(dict(id=key, mode=mode, answer=result)) + "\n")
                existing[(key, mode)] = result
                if count % 20 == 0:
                    print(
                        mode, count, round(time.monotonic() - start), result, flush=True
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("phases", nargs="*", default=["actor", "propose", "verify"])
    p.add_argument("--output", default="predictions.jsonl")
    p.add_argument("--multi-only", action="store_true")
    a = p.parse_args()
    run(a.folder, a.phases, a.output, a.multi_only)
