"""Independent front/back judgments on two opposite proposals, with reversed order."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image

QUESTION = (
    "Two views of the same object are shown side by side. "
    "Which shows the front of the object? "
    "Answer A if it is the left image or B if it is the right image. Reply with the letter only."
)


def main(checkpoint):
    model, processor = load(checkpoint)
    tokens = [processor.tokenizer.encode(c, add_special_tokens=False) for c in "AB"]
    assert all(len(t) == 1 for t in tokens)
    indices = mx.array([t[0] for t in tokens])
    prompt = apply_chat_template(
        processor, model.config, QUESTION, num_images=1, enable_thinking=False
    )
    rows = json.loads(Path("proposals.json").read_text())
    # Only identifiers and geometric proposal indices select files for rendering.
    with Path("side.jsonl").open("w") as output:
        for r in rows:
            index = r["geometric"]
            images = [
                Image.open(Path("ring", r["id"], f"{k}.png")).convert("RGB")
                for k in [index, (index + 18) % 36]
            ]
            values = []
            for order in [images, images[::-1]]:
                panel = Image.new("RGB", (768, 384), "white")
                panel.paste(order[0], (0, 0))
                panel.paste(order[1], (384, 0))
                for token in stream_generate(
                    model,
                    processor,
                    prompt,
                    image=[panel],
                    max_tokens=1,
                    enable_thinking=False,
                ):
                    if token.logprobs is not None:
                        values.append(
                            token.logprobs.reshape(-1)[indices]
                            .astype(mx.float32)
                            .tolist()
                        )
                        break
            assert len(values) == 2
            output.write(
                json.dumps({"id": r["id"], "geometry": index, "logprobs": values})
                + "\n"
            )
            output.flush()


if __name__ == "__main__":
    main(sys.argv[1])
