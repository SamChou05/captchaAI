"""Ask a frozen visual model for a rating of each original quantified statement."""

import json
import sys
import time
from collections import defaultdict

import mlx.core as mx
from mlx_vlm import apply_chat_template, load
from PIL import Image

from fetch import ROOT, path, records

QUANT = ["a few", "many", "few"]


def question(q, obj):
    return (
        f'How accurate is this statement for this image? "There are {q} {obj} in the image." '
        "Rate from 0 (completely inaccurate) to 9 (completely accurate). Answer with one digit."
    )


def score(model, proc, images, obj):
    token = [proc.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(r) == 1 for r in token)
    token = mx.array([r[0] for r in token])
    out = [{} for _ in images]
    cache = None
    for q in QUANT:
        text = apply_chat_template(
            proc, model.config, question(q, obj), num_images=1, enable_thinking=False
        )
        feed = proc(text=[text] * len(images), images=images, return_tensors="np")
        ids = mx.array(feed["input_ids"])
        pix = mx.array(feed["pixel_values"])
        grid = mx.array(feed["image_grid_thw"])
        if cache is None:
            cache, _ = model.vision_tower(pix, grid)
            mx.eval(cache)
        emb = model.get_input_embeddings(
            ids, pixel_values=pix, image_grid_thw=grid, cached_image_features=cache
        )
        raw = model.language_model(
            ids,
            inputs_embeds=emb.inputs_embeds,
            position_ids=emb.position_ids,
            logits_to_keep=1,
        )
        vec = raw.logits[:, -1, :].astype(mx.float32)
        sel = vec[:, token]
        mass = mx.softmax(vec, axis=-1)[:, token].sum(axis=-1)
        mx.eval(sel, mass)
        for r, v, m in zip(out, sel, mass, strict=True):
            r[q] = v.tolist()
            r[q + "_mass"] = float(m)
    return out


def main(weights):
    dst = ROOT / "qwen.jsonl"
    model, proc = load(weights)
    done = (
        {json.loads(s)["image"] for s in dst.read_text().splitlines()}
        if dst.exists()
        else set()
    )
    src = records("images")
    queued = defaultdict(list)
    for r in src:
        queued[r["object"]].append(r["img_name"])
    start = time.time()
    with dst.open("a") as f:
        for key in sorted(queued):
            files = [
                i for i in sorted(queued[key]) if i not in done and path(i).exists()
            ]
            for j in range(0, len(files), 8):
                names = files[j : j + 8]
                images = []
                for i in names:
                    with Image.open(path(i)) as im:
                        images.append(
                            im.convert("RGB").resize(
                                (256, 256), Image.Resampling.LANCZOS
                            )
                        )
                outputs = score(model, proc, images, key)
                for i, z in zip(names, outputs, strict=True):
                    f.write(json.dumps({"image": i, **z}) + "\n")
                    done.add(i)
                f.flush()
            if files:
                print(len(done), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
