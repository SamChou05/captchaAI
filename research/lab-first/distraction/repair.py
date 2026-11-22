"""Resolve malformed multi-box responses by scoring one box at a time."""

import os, json, re
from PIL import Image
import mlx.core as mx
from mlx_vlm import load, generate, apply_chat_template
from boxes import read

mx.set_cache_limit(512 * 1024**2)
model, proc = load(os.environ.get("QWEN_ROOT", "/private/tmp/lab-first/video/qwen"))
question = (
    "For improving this photo, identify the main subject and the two most distracting objects or details "
    "to erase or tone down, while preserving that subject. Give one tight box per region, in that order. "
    "Coordinates [xmin,ymin,xmax,ymax] are integers normalized from 0 to 1000 across width and height."
)
initial = apply_chat_template(
    proc, model.config, question, num_images=1, enable_thinking=False
)
mapping = json.load(open("map.json"))
done = read()
with open("qwen_fix.jsonl", "a") as dst:
    for uid, name in mapping.items():
        if uid in done:
            continue
        im = Image.open("ALLSTIMULI/" + name + ".jpeg").convert("RGB")
        im.thumbnail((560, 560))
        history = initial
        boxes = []
        for k in [
            "Main subject",
            "Most distracting region to remove",
            "Second independent distracting region to remove",
        ]:
            prefix = history + k + " box: ["
            pred = generate(
                model,
                proc,
                prompt=prefix,
                image=im,
                max_tokens=31,
                verbose=False,
                temperature=0,
                enable_thinking=False,
            )
            numbers = re.findall(r"\d+", pred.text)
            if len(numbers) < 4:
                break
            a, b, c, d = [min(1000, int(x)) for x in numbers[:4]]
            box = [min(a, c), min(b, d), max(a, c), max(b, d)]
            boxes.append(box)
            history += k + " box: " + str(box) + "\n"
        print(json.dumps({"id": uid, "text": str(boxes)}), file=dst, flush=True)
