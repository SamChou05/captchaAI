"""Label-blind composition suggestions from a local vision model."""

from pathlib import Path
import os, json, time
from PIL import Image
import mlx.core as mx
from mlx_vlm import load, generate, apply_chat_template

mx.set_cache_limit(512 * 1024**2)
prompt = (
    "Imagine pointing out something a professional editor could erase or tone down to improve this photo, "
    "while preserving its main subject. Identify the main subject and the two most distracting regions you would choose. "
    "Include non-object details if distracting. Give three tight bounding boxes, main subject first, "
    "then best removal suggestion, then a distinct second suggestion. Always give your two best suggestions even if uncertain. "
    "Coordinates are normalized integers in the range 0 to 1000, relative to the width and height. "
    "Return ONLY three arrays in a JSON list [[xmin,ymin,xmax,ymax],[xmin,ymin,xmax,ymax],[xmin,ymin,xmax,ymax]]."
)
model, proc = load(os.environ.get("QWEN_ROOT", "/private/tmp/lab-first/video/qwen"))
text = apply_chat_template(
    proc, model.config, prompt, num_images=1, enable_thinking=False
)
mapping = json.load(open("map.json"))
target = Path("qwen.jsonl")
done = {x["id"] for x in map(json.loads, target.open())} if target.exists() else set()
start = time.monotonic()
with target.open("a") as dst:
    for j, (uid, img) in enumerate(mapping.items()):
        if uid in done:
            continue
        im = Image.open("ALLSTIMULI/" + img + ".jpeg").convert("RGB")
        im.thumbnail((560, 560))
        result = generate(
            model,
            proc,
            prompt=text,
            image=im,
            max_tokens=120,
            temperature=0,
            verbose=False,
            enable_thinking=False,
        )
        print(json.dumps(dict(id=uid, text=result.text)), file=dst, flush=True)
        if j % 16 == 0:
            print(j, round(time.monotonic() - start, 1), flush=True)
