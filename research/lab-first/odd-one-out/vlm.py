"""A general-purpose VLM reads the same three photographs in randomized order."""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from PIL import Image
from qwen import Judge

from packet import images

PROMPT = (
    "The three photos from left to right are A, B and C. Which photo is the most different from the other two? "
    "Similarity may be based on meaning or visual appearance. Choose the odd one out. Answer with exactly one letter, A, B, or C."
)


def main(weights):
    mx.set_default_device(mx.gpu)
    judge = Judge(weights, PROMPT)
    tokens = [
        judge.processor.tokenizer.encode(s, add_special_tokens=False) for s in "ABC"
    ]
    assert all(len(v) == 1 for v in tokens)
    judge.tokens = mx.array([x[0] for x in tokens])
    items = json.load(open("roster.json"))
    path = Path("qwen.jsonl")
    done = (
        {x["index"] for x in map(json.loads, path.open())} if path.exists() else set()
    )
    start = time.monotonic()
    with path.open("a") as out:
        for i, item in enumerate(items):
            if i in done:
                continue
            panel = Image.new("RGB", (672, 224))
            order = images(item)
            for j, n in enumerate(order):
                with Image.open(Path("photos") / n) as source:
                    panel.paste(
                        source.convert("RGB").resize(
                            (224, 224), Image.Resampling.BILINEAR
                        ),
                        (224 * j, 0),
                    )
            panels = []
            for shift in range(3):
                rotated = Image.new("RGB", panel.size)
                for col in range(3):
                    x = (col + shift) % 3 * 224
                    rotated.paste(panel.crop((x, 0, x + 224, 224)), (col * 224, 0))
                panels.append(rotated)
            scores, mass, _ = judge.score(panels)
            mapped = [
                [
                    float(scores[shift, (order.index(k) - shift) % 3])
                    for k in item["files"]
                ]
                for shift in range(3)
            ]
            rec = dict(index=i, mass=mass.tolist(), logits=mapped)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if i % 16 == 0:
                print(
                    i,
                    round(time.monotonic() - start, 1),
                    mx.default_device(),
                    flush=True,
                )


if __name__ == "__main__":
    main(sys.argv[1])
