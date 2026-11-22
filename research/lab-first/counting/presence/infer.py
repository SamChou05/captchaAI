"""Run fixed counting prompts without reading the two-person keys."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def prompts(question):
    suffix = (
        " Respond with a single digit from 0 to 9. Write 9 if there are nine or more."
    )
    noun = question.removeprefix("How many ").removesuffix(" are in the image?")
    return {
        "binary": f"Are there any {noun} in the image? Respond with 1 if yes and 0 if no.",
        "ordinary": question + suffix,
        "zero": question + " Write 0 if there are none." + suffix,
        "strict": question
        + " First check whether the image contains any recognizable examples of the exact object asked about, including its specified color if any. A similar shape or a different object does not count. If none are present, answer 0. Otherwise count the matching objects."
        + suffix,
    }


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def prompt_logits(model, proc, mode, ims, messages):
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, generate

    cache = None
    for variant, prompt in messages.items():
        text = apply_chat_template(
            proc,
            model.config,
            prompt,
            num_images=1,
            enable_thinking=False,
        )
        if mode == "gemma":
            # Native decoding forwards mm_token_type_ids for bidirectional vision.
            # Gemma4Unified.__call__ drops this argument in mlx-vlm 0.7.12.
            assert len(ims) == 1
            result = generate(
                model, proc, text, image=ims, max_tokens=1, temperature=0, verbose=False
            )
            yield variant, result.logprobs.reshape(1, -1).astype(mx.float32)
            continue
        enc = proc(text=[text] * len(ims), images=ims, return_tensors="np")
        x = {k: mx.array(v) for k, v in enc.items()}
        ids = x.pop("input_ids")
        x.pop("attention_mask", None)
        if cache is None:
            pixels = x["pixel_values"].astype(
                model.vision_tower.patch_embed.proj.weight.dtype
            )
            cache, _ = model.vision_tower(pixels, x["image_grid_thw"])
        v = model.get_input_embeddings(ids, **x, cached_image_features=cache)
        result = model.language_model(
            ids,
            inputs_embeds=v.inputs_embeds,
            position_ids=v.position_ids,
            logits_to_keep=1,
        )
        yield variant, result.logits[:, -1, :].astype(mx.float32)


def main(checkpoint, mode, engines, resolution=384):
    import mlx.core as mx
    from mlx_vlm import load

    model, proc = load(checkpoint)
    tokens = [
        proc.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)
    ]
    assert all(len(t) == 1 for t in tokens)
    digit = mx.array([t[0] for t in tokens])
    total = 0
    for generator in ["dalle_3", "imagen_c"]:
        dst = Path(
            mode
            + ("_binary" if engines == ["binary"] else "")
            + "_"
            + generator
            + ".jsonl"
        )
        done = set() if not dst.exists() else {r["id"] for r in read(dst)}
        rows = read(Path(generator + "_manifest.jsonl"))
        groups = defaultdict(list)
        for r in rows:
            if r["id"] not in done:
                groups[r["question"]].append(r)
        batch = 4 if mode == "qwen" else 1
        with dst.open("a") as out:
            for question, examples in groups.items():
                variants = prompts(question)
                for i in range(0, len(examples), batch):
                    inputs = examples[i : i + batch]
                    ims = []
                    for r in inputs:
                        with Image.open(Path("images", r["md5"] + ".png")) as im:
                            im = im.convert("RGB")
                            im.thumbnail((resolution, resolution))
                            ims.append(im)
                    values = [{"id": r["id"]} for r in inputs]
                    messages = {v: variants[v] for v in engines}
                    for variant, logits in prompt_logits(
                        model, proc, mode, ims, messages
                    ):
                        ps = np.array(mx.softmax(logits[:, digit], axis=-1))
                        mass = np.array(
                            mx.softmax(logits, axis=-1)[:, digit].sum(axis=-1)
                        )
                        for obj, v, m in zip(values, ps, mass, strict=True):
                            obj[variant] = v.tolist()
                            obj["mass_" + variant] = float(m)
                    for val in values:
                        print(json.dumps(val), file=out, flush=True)
                    total += len(ims)
                    if total % 25 < batch:
                        print(generator, total, flush=True)
                    mx.clear_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modelpath")
    p.add_argument("name", choices=["qwen", "gemma"])
    p.add_argument("--engines", default="ordinary,zero,strict")
    a = p.parse_args()
    main(a.modelpath, a.name, a.engines.split(","))
