"""Blind Qwen3.5 choices and independent binary scores for each candidate word."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import apply_chat_template, load
from PIL import Image


def ask(prompt, words):
    options = "\n".join(f"{i}. {word}" for i, word in enumerate(words, 1))
    return (
        f'An artist was asked to draw: "{prompt}". Look at the resulting image. '
        "Which of these words expresses the clearest requirement the artist missed? "
        "Choose a number or 0 if they are all depicted faithfully.\n"
        f"0. All there\n{options}\nRespond with one digit only."
    )


def binary(prompt, word):
    return (
        f'An artist was asked to draw: "{prompt}". '
        f'Is the specific requirement expressed by the word "{word}" satisfied in the resulting image? '
        "Consider how the word is used in the prompt, including its relation to the intended object. "
        "Respond with 1 if it is satisfied, 0 if it is missing or incorrect. Respond with one digit only."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/private/tmp/lab-first/video/qwen")
    args = parser.parse_args()
    mx.set_cache_limit(512 * 1024**2)
    model, processor = load(args.model)
    numbers = [
        processor.tokenizer.encode(str(i), add_special_tokens=False) for i in range(7)
    ]
    assert all(len(ids) == 1 for ids in numbers)
    digits = mx.array([i[0] for i in numbers])
    prompts = defaultdict(list)
    for s in Path("manifest.jsonl").read_text().splitlines():
        r = json.loads(s)
        prompts[r["prompt"], tuple(r["words"])].append(r["id"])
    path = Path("vision.jsonl")
    done = (
        {r["id"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )

    def classify(ims, prompt, n):
        text = apply_chat_template(
            processor, model.config, prompt, num_images=1, enable_thinking=False
        )
        feed = processor(text=[text] * len(ims), images=ims, return_tensors="np")
        ids = mx.array(feed["input_ids"])
        feats = model.get_input_embeddings(
            ids,
            pixel_values=mx.array(feed["pixel_values"]),
            image_grid_thw=mx.array(feed["image_grid_thw"]),
        )
        logits = (
            model.language_model(
                ids,
                inputs_embeds=feats.inputs_embeds,
                position_ids=feats.position_ids,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .astype(mx.float32)
        )
        chosen = logits[:, digits[:n]]
        return np.array(mx.softmax(chosen, axis=-1)), np.array(
            mx.exp(chosen - mx.logsumexp(logits, axis=1, keepdims=True)).sum(axis=1)
        )

    start = time.monotonic()
    with path.open("a") as f:
        for (prompt, words), ids in prompts.items():
            ids = [k for k in ids if k not in done]
            if not ids:
                continue
            ims = []
            for k in ids:
                with Image.open("images/" + k + ".png") as img:
                    ims.append(
                        img.convert("RGB").resize((384, 384), Image.Resampling.LANCZOS)
                    )
            scores, mass = classify(ims, ask(prompt, words), len(words) + 1)
            answers = [classify(ims, binary(prompt, w), 2) for w in words]
            risks = np.column_stack([a[:, 0] for a, _ in answers])
            masses = np.column_stack([m for _, m in answers])
            for j, k in enumerate(ids):
                record = {
                    "id": k,
                    "choice": scores[j].tolist(),
                    "failure": risks[j].tolist(),
                    "choice_mass": float(mass[j]),
                    "binary_mass": float(masses[j].mean()),
                }
                f.write(json.dumps(record, allow_nan=False) + "\n")
                done.add(k)
            f.flush()
            print(len(done), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
