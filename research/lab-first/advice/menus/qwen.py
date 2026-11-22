"""Matched visual classifier and menu reader on public ImageNet16H images."""

import csv
import json
import sys
import time
from pathlib import Path
from string import ascii_uppercase

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image


def source():
    with open("model.csv") as f:
        names = {r["image_name"] for r in csv.DictReader(f) if r["category"] != "knife"}
    with open("sorted.csv") as f:
        rows = {
            r["image_name"]: [r[str(i)] for i in range(16)] for r in csv.DictReader(f)
        }
    return {key: rows[key] for key in sorted(names)}


def main(folder, path, menus):
    mx.set_cache_limit(512 * 1024**2)
    model, proc = load(path)
    token = [
        proc.tokenizer.encode(label, add_special_tokens=False)
        for label in ascii_uppercase[:16]
    ]
    assert all(len(t) == 1 for t in token)
    ids = mx.array([t[0] for t in token])
    t0 = time.monotonic()
    count = 0
    for k in menus:
        out = Path("qwen" + str(k) + ".jsonl")
        old = (
            {r["id"] for r in map(json.loads, out.read_text().splitlines())}
            if out.exists()
            else set()
        )
        miss = 0
        with out.open("a") as f:
            for name, words in source().items():
                if name in old:
                    continue
                image = folder / (name + ".png")
                if not image.is_file():
                    miss += 1
                    continue
                im = Image.open(image).convert("RGB")
                choices = sorted(words) if k == 16 else words[:k] + ["Other"]
                hint = (
                    ""
                    if k == 16
                    else "If none of the named categories fits, select Other. "
                )
                prompt = (
                    "Which category best describes the main object in this noisy image? "
                    + hint
                    + "\n".join(f"{a}. {b}" for a, b in zip(ascii_uppercase, choices))
                    + "\nRespond with just the letter of your choice."
                )
                text = apply_chat_template(
                    proc, model.config, prompt, num_images=1, enable_thinking=False
                )
                scores = None
                for chunk in stream_generate(
                    model, proc, text, image=im, max_tokens=1, enable_thinking=False
                ):
                    if chunk.logprobs is not None:
                        scores = (
                            chunk.logprobs.reshape(-1)[ids[: len(choices)]]
                            .astype(mx.float32)
                            .tolist()
                        )
                assert scores is not None
                row = dict(id=name, choices=choices, logits=scores)
                print(json.dumps(row), file=f, flush=True)
                count += 1
                if count % 200 == 0:
                    print(k, count, round(time.monotonic() - t0), flush=True)
        print("missing", k, miss, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], list(map(int, sys.argv[3:])))
