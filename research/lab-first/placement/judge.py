"""Frozen 4-bit Qwen decisions, using only composites and class name."""

import json
import sys
import time
from collections import defaultdict

import mlx.core as mx
from mlx_vlm import apply_chat_template, load
from PIL import Image, ImageOps

from assets import ROOT, path
from sample import load as examples

RULES = "Consider whether the object is physically supported, belongs in that spot, has a plausible size and perspective, and overlaps other objects naturally. Ignore lighting, color, shadows and cutout edges."


def prompt(category, paired):
    if paired:
        return f"The same {category} has been pasted at two positions in the same scene. Which image shows the more plausible placement of the {category}? {RULES} Answer only A for the first image or B for the second image."
    return f"A {category} has been pasted into this scene. Is the placement of the {category} plausible? {RULES} Answer only Yes or No."


def logits(model, proc, category, batch, paired):
    answers = ["A", "B"] if paired else ["Yes", "No"]
    ids = [proc.tokenizer.encode(s, add_special_tokens=False) for s in answers]
    assert all(len(tokens) == 1 for tokens in ids)
    idx = mx.array([z[0] for z in ids])
    template = apply_chat_template(
        proc,
        model.config,
        prompt(category, paired),
        num_images=2 if paired else 1,
        enable_thinking=False,
    )
    feed = proc(
        text=[template] * len(batch),
        images=[img for task in batch for img in task],
        return_tensors="np",
    )
    token = mx.array(feed["input_ids"])
    emb = model.get_input_embeddings(
        token,
        pixel_values=mx.array(feed["pixel_values"]),
        image_grid_thw=mx.array(feed["image_grid_thw"]),
    )
    raw = model.language_model(
        token,
        inputs_embeds=emb.inputs_embeds,
        position_ids=emb.position_ids,
        logits_to_keep=1,
    )
    scores = raw.logits[:, -1, :].astype(mx.float32)
    values = scores[:, idx]
    mass = mx.softmax(scores, axis=-1)[:, idx].sum(axis=-1)
    mx.eval(values, mass)
    return [v.tolist() + [float(m)] for v, m in zip(values, mass, strict=True)]


def picture(item):
    with Image.open(path(item, "image")) as im:
        return ImageOps.pad(
            im.convert("RGB"),
            (384, 384),
            Image.Resampling.LANCZOS,
            color=(128, 128, 128),
        )


def main(model, proc, split):
    fn = ROOT / f"{split}_qwen.jsonl"
    done = (
        {tuple(json.loads(s)["items"]) for s in fn.read_text().splitlines()}
        if fn.exists()
        else set()
    )
    groups = defaultdict(list)
    for pair in examples(split):
        ids = tuple(r["id"] for r in pair)
        if ids not in done:
            groups[pair[0]["cat"]].append(pair)
    start = time.time()
    with fn.open("a") as f:
        for category, seq in groups.items():
            for offset in range(0, len(seq), 3):
                items = seq[offset : offset + 3]
                pics = [[picture(r) for r in pair] for pair in items]
                n = len(items[0])
                binary = logits(
                    model, proc, category, [[im] for p in pics for im in p], False
                )
                paired = []
                if n == 2:
                    paired = logits(
                        model,
                        proc,
                        category,
                        [p for ps in pics for p in (ps, ps[::-1])],
                        True,
                    )
                for j, pair in enumerate(items):
                    result = {
                        "items": [r["id"] for r in pair],
                        "binary": binary[j * n : j * n + n],
                        "paired": paired[j * n : j * n + n],
                    }
                    f.write(json.dumps(result) + "\n")
                    done.add(tuple(result["items"]))
                f.flush()
                print(split, len(done), time.time() - start, flush=True)


if __name__ == "__main__":
    model, proc = load(sys.argv[1])
    for split in sys.argv[2:]:
        main(model, proc, split)
