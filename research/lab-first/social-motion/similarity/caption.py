"""Generate an automatic description using the public still and estimated poses."""

import json
import sys
from pathlib import Path

from mlx_vlm import apply_chat_template, generate, load
from PIL import Image

S = "On the left is a still from a 3-second video of two people. On the right are eight estimated skeleton poses across the clip in time order. In one short sentence describe what the people are doing and how they interact, including whether they are doing it together. Focus on the activities and relationship. Give only the caption."


def main(weights):
    model, proc = load(weights)
    prompt = apply_chat_template(
        proc, model.config, S, num_images=1, enable_thinking=False
    )
    dst = Path("captions.jsonl")
    done = (
        {r["id"] for r in map(json.loads, dst.read_text().splitlines())}
        if dst.exists()
        else set()
    )
    with dst.open("a") as f:
        for r in json.loads(Path("items.json").read_text()):
            uid = r["id"]
            if uid in done:
                continue
            img = Image.open(f"panels/{uid}.png").convert("RGB")
            result = generate(
                model,
                proc,
                prompt,
                image=[img],
                max_tokens=52,
                temperature=0,
                verbose=False,
                enable_thinking=False,
            )
            print(
                json.dumps({"id": uid, "caption": result.text.strip()}),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
