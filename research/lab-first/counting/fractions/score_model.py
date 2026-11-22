"""Frozen Qwen3.5-9B scores for two original Task 3 questions and their combination."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load
from PIL import Image

from pairs import question


def prepare(record, size):
    with Image.open(record["file"]) as image:
        return image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def score(model, processor, ims, item, kinds):
    cache = None
    out = [{} for _ in ims]
    for kind in kinds:
        options = ["A", "B", "C", "D"] if kind == "pair" else ["Yes", "No"]
        ids = [processor.tokenizer.encode(q, add_special_tokens=False) for q in options]
        assert all(len(y) == 1 for y in ids)
        special = mx.array([y[0] for y in ids])
        text = apply_chat_template(
            processor,
            model.config,
            question(item, kind),
            num_images=1,
            enable_thinking=False,
        )
        feed = processor(text=[text] * len(ims), images=ims, return_tensors="np")
        tok = mx.array(feed["input_ids"])
        pix = mx.array(feed["pixel_values"])
        shape = mx.array(feed["image_grid_thw"])
        if cache is None:
            cache, _ = model.vision_tower(pix, shape)
            mx.eval(cache)
        inputs = model.get_input_embeddings(
            tok, pixel_values=pix, image_grid_thw=shape, cached_image_features=cache
        )
        result = model.language_model(
            tok,
            inputs_embeds=inputs.inputs_embeds,
            position_ids=inputs.position_ids,
            logits_to_keep=1,
        )
        all_logits = result.logits[:, -1].astype(mx.float32)
        selected = all_logits[:, special]
        mass = mx.softmax(all_logits, axis=-1)[:, special].sum(axis=-1)
        mx.eval(selected, mass)
        for i, r in enumerate(out):
            r[kind] = selected[i].tolist()
            r[kind + "_mass"] = float(mass[i])
    return out


def run(args):
    rows = [
        json.loads(l) for l in Path("cache/model_input.jsonl").read_text().splitlines()
    ]
    grouped = defaultdict(list)
    path = Path("qwen.jsonl")
    if args.binary:
        from reader import records

        ids = {r["id"] for g in records() for r in g if r["kind"] != "color"}
        rows = [r for r in rows if r["id"] in ids]
        path = Path("binary.jsonl")
    done = (
        {json.loads(x)["id"] for x in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    for r in rows:
        if r["id"] not in done:
            grouped[r["first"], r["second"]].append(r)
    model, proc = load(args.weights)
    # Process color prompts first and deterministic input order otherwise.
    start = time.time()

    def priority(k):
        return not any(
            s in " ".join(k).lower() for s in ("red?", "orange", "blue?", "black")
        )

    with path.open("a") as f:
        for group in sorted(grouped, key=priority):
            g = grouped[group]
            for j in range(0, len(g), args.batch):
                batch = g[j : j + args.batch]
                size = 320 if not priority(group) else 256
                kinds = ["pair", "first", "second"] if not priority(group) else ["pair"]
                if args.binary:
                    kinds = ["second"]
                predictions = score(
                    model, proc, [prepare(r, size) for r in batch], batch[0], kinds
                )
                for row, p in zip(batch, predictions, strict=True):
                    f.write(json.dumps({"id": row["id"], **p}) + "\n")
                    done.add(row["id"])
                f.flush()
            print(len(done), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights")
    ap.add_argument("--binary", action="store_true")
    ap.add_argument("--batch", type=int, default=12)
    run(ap.parse_args())
