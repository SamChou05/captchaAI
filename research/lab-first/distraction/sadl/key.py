"""Build label-blind menus and ask a local vision model three independent questions."""

import base64
import io
import itertools
import json
import random
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from analyze import read_source

REVISION = "5678cc87b9f81dcfba763ec77628eeb2136ef92c"
SPACE = "https://huggingface.co/spaces/ct101apcs/SADL/resolve/" + REVISION
API = "https://huggingface.co/api/spaces/ct101apcs/SADL/revision/" + REVISION
ENDPOINT = "http://127.0.0.1:49161/v1/chat/completions"


def fetch(url, output):
    if output.exists():
        return
    part = output.with_suffix(".tmp")
    subprocess.run(["curl", "-fLsS", "--retry", "2", url, "-o", str(part)], check=True)
    part.replace(output)


def valid(box, width, height):
    if box is None or len(box) != 4:
        return False
    x, y, w, h = box
    return (
        min(w / width, h / height) >= 0.055
        and x >= 0
        and y >= 0
        and x + w <= width
        and y + h <= height
    )


def iou(a, b):
    x, y, w, h = a
    xx, yy, ww, hh = b
    intersection = max(0, min(x + w, xx + ww) - max(x, xx)) * max(
        0, min(y + h, yy + hh) - max(y, yy)
    )
    return intersection / (w * h + ww * hh - intersection)


def choices(images, available):
    rng = random.Random(260630393)
    pool = []
    for image in images:
        if image["source_path"] not in available:
            continue
        w, h = image["image_size"]["width"], image["image_size"]["height"]
        cases = list(image["cases"])
        rng.shuffle(cases)
        for case in cases:
            target = case["target"]
            if not valid(target["bbox"], w, h):
                continue
            objects = [o for o in case["candidates"] if valid(o["bbox"], w, h)]
            combos = [
                (target, *group)
                for group in itertools.combinations(objects, 3)
                if all(
                    iou(a["bbox"], b["bbox"]) <= 0.25
                    for a, b in itertools.combinations([target, *group], 2)
                )
            ]
            if combos:
                selected = list(rng.choice(combos))
                rng.shuffle(selected)
                pool.append((image, case, selected))
                break
    print("eligible images", len(pool), flush=True)
    return rng.sample(pool, min(80, len(pool)))


def panel(path, objects, source_size):
    with Image.open(path) as file:
        picture = ImageOps.contain(file.convert("RGB"), (316, 212), Image.Resampling.LANCZOS)
    sx = picture.width / source_size["width"]
    sy = picture.height / source_size["height"]
    canvas = Image.new("RGB", (640, 480), "#161616")
    font = ImageFont.load_default(size=22)
    for j, obj in enumerate(objects):
        x, y, w, h = obj["bbox"]
        region = picture.copy()
        draw = ImageDraw.Draw(region)
        draw.rectangle(
            (round(x * sx), round(y * sy), round((x + w) * sx) - 1, round((y + h) * sy) - 1),
            outline="#ff2200",
            width=3,
        )
        left, top = j % 2 * 320, j // 2 * 240
        canvas.paste(
            region, (left + (320 - picture.width) // 2, top + 26 + (212 - picture.height) // 2)
        )
        ImageDraw.Draw(canvas).text((left + 152, top - 1), str(j + 1), font=font)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def questions(subject):
    intro = "The same photo appears four times. In each numbered panel a different object is boxed in red. "
    focus = f"Keep the {subject} as the focus. "
    erase = "Which boxed object would you erase as a distraction? Reply with its panel number from 1 to 4, or 0 to leave the photo unchanged. Output just one digit."
    return {
        "named": intro + focus + erase,
        "unnamed": intro + erase,
        "identify": intro + f"Which panel boxes the {subject}? Output just its number (1 to 4).",
    }


def call(picture, question):
    blocks = [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(picture).decode()},
        },
        {"type": "text", "text": question},
    ]
    body = {
        "messages": [{"role": "user", "content": blocks}],
        "max_tokens": 5,
        "temperature": 0,
        "seed": 42,
    }
    request = urllib.request.Request(
        ENDPOINT, json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=180) as resp:
        return json.load(resp)["choices"][0]["message"]["content"].strip()


def main(source, work):
    images = read_source(source)
    work = Path(work)
    (work / "images").mkdir(parents=True, exist_ok=True)
    fetch(API, work / "files.json")
    available = {
        item["rfilename"] for item in json.loads((work / "files.json").read_text())["siblings"]
    }
    menus = choices(images, available)
    paths = [i["source_path"] for i, _, _ in menus]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda p: fetch(SPACE + "/" + p, work / p), paths))
    with (work / "key.jsonl").open("w") as out:
        for image, case, objects in menus:
            picture = panel(work / image["source_path"], objects, image["image_size"])
            record = {
                "case": case["case_id"],
                "options": [o.get("candidate_id", "main") for o in objects],
            }
            for name, question in questions(case["target"]["label"]).items():
                record[name] = call(picture, question)
            out.write(json.dumps(record) + "\n")
            out.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
