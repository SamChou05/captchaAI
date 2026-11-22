"""Run a single slide through a local, fixed Qwen3.5-9B judge."""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image

PROMPT = (
    "Check this presentation slide for occluded content. Does any element block "
    "another element, even partially, so that some text, an image or other "
    "meaningful content is hidden? Consider overlapping text as well as text "
    "covered by another object. Intentional layering is fine when all content "
    "remains visible. Judge only occlusion. Answer Yes or No."
)


def main(weights):
    model, proc = load(weights)
    tokens = mx.array(
        [proc.tokenizer.encode(s, add_special_tokens=False)[0] for s in ["Yes", "No"]]
    )
    prompt = apply_chat_template(
        proc, model.config, PROMPT, num_images=1, enable_thinking=False
    )
    path = Path("qwen.jsonl")
    done = (
        {r["id"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    ids = [
        r["id"]
        for r in map(json.loads, Path("manifest.jsonl").read_text().splitlines())
        if r["order"] < 80
    ]
    start = time.perf_counter()
    with path.open("a") as out:
        for key in ids:
            if key in done:
                continue
            file = Path("corpus/data/images") / f"slide_{key}.png"
            with Image.open(file) as f:
                image = f.convert("RGB")
                image.thumbnail((768, 768), Image.Resampling.LANCZOS)
            result = None
            for part in stream_generate(
                model, proc, prompt, image=[image], max_tokens=1, enable_thinking=False
            ):
                if part.logprobs is not None:
                    lp = part.logprobs.reshape(-1)[tokens].astype(mx.float32).tolist()
                    result = {
                        "id": key,
                        "yes": lp[0],
                        "no": lp[1],
                        "token": int(part.token),
                        "length": part.prompt_tokens,
                    }
            assert result
            print(json.dumps(result), file=out, flush=True)
            done.add(key)
            if len(done) % 20 == 0:
                print(len(done), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
