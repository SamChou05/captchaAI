"""Estimate the speed of a first-click response to an actual nightjar photograph."""

import json
import sys

import mlx.core as mx
from mlx_vlm import load

from birds import photos, views

PROMPT = "A first-time viewer sees this photograph and is asked to tap the nightjar (a bird) as soon as they see it. Consider viewers who ultimately find it. How long is a typical viewer likely to need? A. Under 1 second. B. 1–3 seconds. C. 3–6 seconds. D. 6–15 seconds. E. Over 15 seconds. Reply with just the letter A, B, C, D or E."


def main(weights):
    model, proc = load(weights)
    mx.set_cache_limit(512 * 1024**2)
    msg = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
        }
    ]
    template = proc.apply_chat_template(
        msg, enable_thinking=False, tokenize=False, add_generation_prompt=True
    )
    ids = mx.array(
        [proc.tokenizer.encode(k, add_special_tokens=False)[0] for k in "ABCDE"]
    )
    with open("qwen.jsonl", "w") as f:
        for uid, pic in photos().items():
            results = []
            for im, _ in views(*pic):
                inputs = proc(
                    text=template, images=[im.resize((672, 512))], return_tensors="mlx"
                )
                v = (
                    model(
                        inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        image_grid_thw=inputs["image_grid_thw"],
                        logits_to_keep=1,
                    )
                    .logits[0, -1]
                    .astype(mx.float32)
                )
                results.append(mx.softmax(v[ids]).tolist())
                mx.clear_cache()
            print(
                json.dumps({"id": uid, "p": results}, allow_nan=False),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
