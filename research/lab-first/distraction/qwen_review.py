"""Current visual judge forecasts whether people would mark a proposed location."""

import json, sys, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import mlx.core as mx
from mlx_vlm import load, apply_chat_template, stream_generate

question = (
    "A person will see this photo WITHOUT the circle and can mark distracting parts they would ask "
    "an editor to remove or tone down. They can skip if there is no distraction. The ring is only "
    "to indicate a possible location to you. What is the most likely choice? "
    "A: Mark the location centered in the pink ring (possibly with other locations). "
    "B: Leave the photo as is, marking nothing. "
    "C: Mark another location without marking this one. "
    "Reply only A, B or C."
)
mx.set_cache_limit(512 * 1024**2)
m, p = load(os.environ.get("QWEN_ROOT", "/private/tmp/lab-first/video/qwen"))
confirm = len(sys.argv) > 1 and sys.argv[1] == "confirm"
root = "../" if confirm else ""
opt = np.load("options.npz")
mapping = json.load(open("map.json"))
q = apply_chat_template(p, m.config, question, num_images=1, enable_thinking=False)
ids = mx.array([p.tokenizer.encode(k, add_special_tokens=False)[0] for k in "ABC"])
f = Path("qwen_review.jsonl")
seen = {r["id"] for r in map(json.loads, f.open())} if f.exists() else set()
with f.open("a") as out:
    for j, name in enumerate(opt["ids"]):
        if name in seen:
            continue
        src = Image.open(root + "ALLSTIMULI/" + mapping[name] + ".jpeg").convert("RGB")
        src.thumbnail((560, 560))
        data = {}
        for idx in (0,) if confirm else (6, 7):
            image = src.copy()
            x, y = opt["points"][j, idx] * np.array(src.size)
            ImageDraw.Draw(image).ellipse(
                (x - 13, y - 13, x + 13, y + 13), outline="#ff00d4", width=3
            )
            prob = None
            for part in stream_generate(
                m, p, q, image=image, max_tokens=1, enable_thinking=False
            ):
                if part.logprobs is not None:
                    prob = mx.softmax(
                        part.logprobs.reshape(-1)[ids].astype(mx.float32)
                    ).tolist()
            assert prob
            data["codex1" if confirm else "codex" + str(idx - 5)] = prob
        print(json.dumps(dict(id=str(name), **data)), file=out, flush=True)
