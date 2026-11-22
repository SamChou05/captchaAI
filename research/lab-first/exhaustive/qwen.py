"""Score proposed objects from their image, box and class with Qwen3.5."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image, ImageDraw

from prepare import author_rows

PROMPT = (
    "Both views show the same photo, overview on the left and zoom on the right. "
    "The magenta outline identifies one candidate object. Is the object inside "
    "the outlined box a {label}? Judge only this specific object, including "
    "partly visible objects. Answer Yes or No."
)


def views(image, box):
    x1, y1, x2, y2 = box
    w, h = image.size
    margin = max(6, max(x2 - x1, y2 - y1) // 2)
    crop = (max(0, x1 - margin), max(0, y1 - margin), min(w, x2 + margin), min(h, y2 + margin))
    panels = []
    for bounds, limit in [((0, 0, w, h), 448), (crop, 256)]:
        panel = image.crop(bounds)
        scale = limit / max(panel.size)
        panel = panel.resize(tuple(max(1, round(v * scale)) for v in panel.size))
        outline = [round((v - bounds[i % 2]) * scale) for i, v in enumerate(box)]
        ImageDraw.Draw(panel).rectangle(
            (outline[0] - 2, outline[1] - 2, outline[2] + 2, outline[3] + 2),
            outline="magenta",
            width=2,
        )
        panels.append(panel)
    left, right = panels
    shown = Image.new(
        "RGB", (left.width + 4 + right.width, max(left.height, right.height)), "#777777"
    )
    shown.paste(left, (0, 0))
    shown.paste(right, (left.width + 4, 0))
    return shown


def question(names, menus, row, mode):
    if mode == "qwen":
        return PROMPT.format(label=names[row["class"]]), ["Yes", "No"], 0
    menu = sorted(menus[row["group"]])
    options = [names[label] for label in menu] + ["can't solve"]
    letters = list("ABCDEFGHIJKLM"[: len(options)])
    text = " ".join(f"{letter}. {label}" for letter, label in zip(letters, options, strict=True))
    prompt = (
        "Both views show the same photo, overview on the left and zoom on the right. "
        "The magenta outline identifies one candidate object. Which class best describes "
        "the object inside the outlined box? Choose can't solve if unsure or none fit. "
        f"Answer with the letter only. {text}"
    )
    return prompt, letters, menu.index(row["class"])


def main(weights, mode):
    menus = defaultdict(set)
    for _, group, item in author_rows():
        menus[group].add(item["proposed_class"])
    model, proc = load(weights)
    path = Path(mode + ".jsonl")
    done = (
        {r["id"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    names = {
        r["name"].replace(" ", ""): r["name"]
        for r in json.loads(Path("orig-instances.json").read_text())["categories"]
    }
    with path.open("a") as out:
        for row in map(json.loads, Path("sample.jsonl").read_text().splitlines()):
            if row["id"] in done:
                continue
            with Image.open(Path("images") / row["image"]) as image:
                shown = views(image.convert("RGB"), row["bbox"])
            text, labels, target = question(names, menus, row, mode)
            ids = [proc.tokenizer.encode(s, add_special_tokens=False) for s in labels]
            assert all(len(k) == 1 for k in ids)
            tokens = mx.array([k[0] for k in ids])
            prompt = apply_chat_template(
                proc, model.config, text, num_images=1, enable_thinking=False
            )
            scores = None
            for part in stream_generate(
                model, proc, prompt, image=[shown], max_tokens=1, enable_thinking=False
            ):
                if part.logprobs is not None:
                    scores = part.logprobs.reshape(-1)[tokens].astype(mx.float32).tolist()
            assert scores
            if mode == "qwen":
                values = {"yes": scores[0], "no": scores[1]}
            else:
                chosen = scores.pop(target)
                values = {
                    "menu_log_odds": round(chosen - math.log(sum(math.exp(x) for x in scores)), 7)
                }
            print(json.dumps({"id": row["id"], **values}), file=out, flush=True)


if __name__ == "__main__":
    for mode in ("menu", "qwen"):
        main(sys.argv[1], mode)
