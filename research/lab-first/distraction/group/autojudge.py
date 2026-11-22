"""Qwen estimates free-response support for two proposed locations."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image, ImageDraw

from packet import ROOT

QUESTION = """Many people see the ORIGINAL unmarked photo and can freely paint any regions they wish a professional editor to remove or tone down. They can mark nothing, one region, or several. A cyan ring and magenta ring indicate two possible locations for you. Viewers do not see the rings. What will a typical person paint?
A. Both the cyan point and the magenta point as two distinct distractions, possibly with others.
B. The cyan point and at least one separate distraction, leaving the magenta point untouched.
C. At least one separate distraction outside the cyan object, leaving the cyan point untouched.
D. Nothing or only the cyan object.
Reply only A, B, C or D."""


def main(model):
    mx.set_cache_limit(512 * 1024**2)
    m, p = load(model)
    q = apply_chat_template(p, m.config, QUESTION, num_images=1, enable_thinking=False)
    ids = mx.array([p.tokenizer.encode(k, add_special_tokens=False)[0] for k in "ABCD"])
    out = Path("automatic/qwen.jsonl")
    done = (
        {row["id"] for row in map(json.loads, out.read_text().splitlines())}
        if out.exists()
        else set()
    )
    rows = json.loads(Path("automatic.json").read_text())
    positions = np.loadtxt("automatic/answers.csv", delimiter=",")
    with out.open("a") as f:
        for v, pos in zip(rows, positions):
            if v["id"] in done:
                continue
            im = Image.open(ROOT / v["path"]).convert("RGB")
            im.thumbnail((560, 560))
            draw = ImageDraw.Draw(im)
            for pt, color in [
                ((v["cx"], v["cy"]), "#00ffff"),
                (pos[1:3] / 100, "#ff00d4"),
            ]:
                x, y = np.array(pt) * np.array(im.size)
                draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline=color, width=3)
            prob = None
            for part in stream_generate(
                m, p, q, image=im, max_tokens=1, enable_thinking=False
            ):
                if part.logprobs is not None:
                    prob = mx.softmax(
                        part.logprobs.reshape(-1)[ids].astype(mx.float32)
                    ).tolist()
            assert prob
            print(
                json.dumps({"id": v["id"], "prob": prob, "xy": pos[1:3].tolist()}),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
