"""Run a local Qwen3.5-9B on icon or drawing recognition."""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate

PROMPTS = {
    "panels": (
        "ABCD",
        "Please select the object that best matches the sketch. "
        "The drawing is on top, and the four options A, B, C and D are below. "
        "Reply with only the letter.",
    ),
    "gui": (
        "ABCDEFGHI",
        "Which icon best describes the applied filter? The image shows the original "
        "on the left and the named filter applied on the right. Choose one of the "
        "nine icons A to I below. Reply with only the letter.",
    ),
    "animals": (
        "ABCDE",
        "Which animal goes with this drawing? A: Bird. B: Dog. C: Fish. D: Rabbit. "
        "E: Don't know. Reply with the letter only.",
    ),
}


def main(model_dir, task):
    choices, question = PROMPTS[task]
    images = Path(".work") / task
    assert images.is_dir()
    model, proc = load(model_dir)
    tokens = [proc.tokenizer.encode(c, add_special_tokens=False) for c in choices]
    assert all(len(t) == 1 for t in tokens)
    ids = mx.array([t[0] for t in tokens])
    outputs = Path("qwen.jsonl" if task == "panels" else f"qwen_{task}.jsonl")
    done = {json.loads(line)["id"] for line in outputs.open()} if outputs.exists() else set()
    prompt = apply_chat_template(proc, model.config, question, num_images=1, enable_thinking=False)
    start = time.monotonic()
    with outputs.open("a") as f:
        for i, path in enumerate(sorted(images.glob("*.png"))):
            if path.stem in done:
                continue
            result = None
            for token in stream_generate(
                model, proc, prompt, image=str(path), max_tokens=1, enable_thinking=False
            ):
                if token.logprobs is None:
                    continue
                lp = token.logprobs.reshape(-1)[ids].astype(mx.float32)
                result = dict(id=path.stem, logits=lp.tolist())
                assert token.prompt_tokens > 80
            assert result
            f.write(json.dumps(result, allow_nan=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(i, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
