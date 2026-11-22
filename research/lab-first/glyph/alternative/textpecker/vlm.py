"""Frozen Qwen3.5-9B visual judgment of structural anomalies."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image, ImageOps

PROMPT = (
    "Is there at least one character or fused word in this generated text whose "
    "shape is structurally malformed or unrecognizable because of missing, extra, "
    "merged, distorted or blurred strokes? Judge the visible shapes. Ignore spelling "
    "and meaning, and allow normal font variations. Answer Yes or No."
)


def main(weights):
    model, proc = load(weights)
    prompt = apply_chat_template(proc, model.config, PROMPT, num_images=1, enable_thinking=False)
    ids = [proc.tokenizer.encode(c, add_special_tokens=False) for c in ("Yes", "No")]
    assert all(len(x) == 1 for x in ids)
    tokens = mx.array([k[0] for k in ids])
    dest = Path("vlm.jsonl")
    done = (
        {r["key"] for r in map(json.loads, dest.read_text().splitlines())}
        if dest.exists()
        else set()
    )
    with dest.open("a") as out:
        for file in sorted(Path("crops").glob("*.png")):
            if file.stem in done:
                continue
            with Image.open(file) as im:
                shown = ImageOps.pad(im.convert("RGB"), (384, 128), color="white")
            scores = None
            for part in stream_generate(
                model, proc, prompt, image=[shown], max_tokens=1, enable_thinking=False
            ):
                if part.logprobs is not None:
                    scores = part.logprobs.reshape(-1)[tokens].astype(mx.float32).tolist()
            assert scores
            print(json.dumps({"key": file.stem, "vlm": scores}), file=out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
