"""Local Qwen3.5-9B judges composition under both left/right orders."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image, ImageOps

from data import pairs

PROMPT = (
    "The upper photo is the source. Below it are two possible crops from this "
    "same photo. Which crop is more beautiful in terms of composition? "
    "Please choose the more preferable one even if both have weaknesses. "
    "Answer A for bottom left or B for bottom right. One letter only."
)


def panel(source, views):
    canvas = Image.new("RGB", (452, 420), "#777777")
    for (image, side), (x, y) in zip(
        [(source, 192), (views[0], 224), (views[1], 224)], [(130, 0), (0, 196), (228, 196)]
    ):
        canvas.paste(ImageOps.pad(image, (side, side), color="#777777"), (x, y))
    return canvas


def main(weights):
    model, proc = load(weights)
    prompt = apply_chat_template(proc, model.config, PROMPT, num_images=1, enable_thinking=False)
    ids = [proc.tokenizer.encode(c, add_special_tokens=False) for c in ("A", "B")]
    assert all(len(x) == 1 for x in ids)
    tokens = mx.array([x[0] for x in ids])
    dest = Path("vlm.jsonl")
    done = (
        {r["key"] for r in map(json.loads, dest.read_text().splitlines())}
        if dest.exists()
        else set()
    )
    with dest.open("a") as out:
        for key, original, crops in pairs(limit=128):
            if key in done:
                continue
            vals = []
            for order in (crops, crops[::-1]):
                result = None
                for part in stream_generate(
                    model,
                    proc,
                    prompt,
                    image=[panel(original, order)],
                    max_tokens=1,
                    enable_thinking=False,
                ):
                    if part.logprobs is not None:
                        result = part.logprobs.reshape(-1)[tokens].astype(mx.float32).tolist()
                assert result
                vals.append(result)
            print(json.dumps({"key": key, "qwen": vals}), file=out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
