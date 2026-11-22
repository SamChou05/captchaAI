"""Apply the same blinded sixteen-way Qwen prompt as the advice-study control."""

import json
import sys
from pathlib import Path
from string import ascii_uppercase

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image

NAMES = [
    "airplane",
    "bear",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "car",
    "cat",
    "chair",
    "clock",
    "dog",
    "elephant",
    "keyboard",
    "knife",
    "oven",
    "truck",
]


def main(weights, levels):
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(weights)
    menu = "\n".join(f"{a}. {b}" for a, b in zip(ascii_uppercase, NAMES))
    q = (
        "Which category best describes the main object in this noisy image? "
        + menu
        + "\nRespond with just the letter of your choice."
    )
    prompt = apply_chat_template(
        proc, model.config, q, num_images=1, enable_thinking=False
    )
    tokens = mx.array(
        [
            proc.tokenizer.encode(s, add_special_tokens=False)[0]
            for s in ascii_uppercase[:16]
        ]
    )
    for level in levels:
        out = Path("qwen" + level + ".jsonl")
        done = (
            {r["id"] for r in map(json.loads, out.read_text().splitlines())}
            if out.exists()
            else set()
        )
        with out.open("a") as sink:
            for path in sorted((Path("images") / level).glob("*.png")):
                if path.stem in done:
                    continue
                scores = None
                for chunk in stream_generate(
                    model,
                    proc,
                    prompt,
                    image=Image.open(path).convert("RGB"),
                    max_tokens=1,
                    enable_thinking=False,
                ):
                    if chunk.logprobs is not None:
                        scores = (
                            chunk.logprobs.reshape(-1)[tokens]
                            .astype(mx.float32)
                            .tolist()
                        )
                assert scores is not None
                print(
                    json.dumps({"id": path.stem, "choices": NAMES, "logits": scores}),
                    file=sink,
                    flush=True,
                )
        print(level, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
