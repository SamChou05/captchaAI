"""Direct four-view vision-language baseline; receives only images and a question."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load, stream_generate
from PIL import Image, ImageDraw, ImageFont

QUESTION = (
    "Four views of the same object are labeled A, B, C and D. "
    "Which view shows this object directly from the front? "
    "Reply with the letter only."
)


def render(root, views):
    panel = Image.new("RGB", (768, 832), "white")
    draw = ImageDraw.Draw(panel)
    for j, view in enumerate(views):
        im = Image.open(root / view).convert("RGB")
        assert im.size == (384, 384)
        x, y = 384 * (j % 2), 416 * (j // 2)
        panel.paste(im, (x, y + 32))
        draw.text(
            (x + 192, y + 16),
            "ABCD"[j],
            fill="black",
            font=ImageFont.load_default(size=24),
            anchor="mm",
        )
    return panel


def main(checkpoint, manifest, out):
    model, proc = load(checkpoint)
    tokens = [proc.tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"]
    assert all(len(t) == 1 for t in tokens)
    ids = mx.array([a[0] for a in tokens])
    prompt = apply_chat_template(proc, model.config, QUESTION, num_images=1, enable_thinking=False)
    rows = json.loads(manifest.read_text())
    done = {r["id"] for r in map(json.loads, out.open())} if out.exists() else set()
    with out.open("a") as f:
        for r in rows:
            if r["id"] in done:
                continue
            panel = render(manifest.parent, r["views"])
            values = None
            for token in stream_generate(
                model, proc, prompt, image=[panel], max_tokens=1, enable_thinking=False
            ):
                if token.logprobs is None:
                    continue
                logits = token.logprobs.reshape(-1)[ids].astype(mx.float32)
                values = dict(
                    id=r["id"],
                    choice=int(mx.argmax(logits).item()),
                    scores=mx.softmax(logits, axis=-1).tolist(),
                    letter_mass=mx.exp(logits).sum().item(),
                )
            assert values
            f.write(json.dumps(values, allow_nan=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path("qwen.jsonl"))
