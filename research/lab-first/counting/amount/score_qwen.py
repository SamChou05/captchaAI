"""Ask Qwen for a direct amount choice, presence answer or numerical count."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_vlm import apply_chat_template, load
from PIL import Image


def prompt(row, kind):
    if kind == "menu":
        return row[
            "question"
        ] + "\nChoose one option. Respond with its digit alone.", row["choices"]
    if len(row["choices"]) != 3:
        return None
    entity = row["question"].splitlines()[1].split("There are no ")[1].rstrip(".")
    if kind == "present":
        return (
            f"Are there any visible {entity}? Reply 0 for no, 1 for yes. Give one digit.",
            [0, 1],
        )
    return (
        f"How many {entity} are visible? Return a single digit 0 through 9. Use 0 when absent and 9 for nine or more.",
        list(range(10)),
    )


def run(path, kind, model, processor, tokens):
    modes = defaultdict(list)
    output = path / (kind + ".jsonl")
    computed = (
        {r["id"] for r in map(json.loads, output.read_text().splitlines())}
        if output.exists()
        else set()
    )
    for row in map(json.loads, (path / "manifest.jsonl").read_text().splitlines()):
        settings = prompt(row, kind)
        if row["id"] in computed or settings is None:
            continue
        desc, choices = settings
        modes[desc, tuple(choices)].append(row)
    with output.open("a") as file:
        for (desc, choices), items in sorted(modes.items()):
            text = apply_chat_template(
                processor, model.config, desc, num_images=1, enable_thinking=False
            )
            positions = mx.array([tokens[c] for c in choices])
            for ix in range(0, len(items), 4):
                batch = items[ix : ix + 4]
                images = []
                for row in batch:
                    im = Image.open(path / row["image_path"]).convert("RGB")
                    im.thumbnail((384, 384))
                    images.append(im)
                feed = processor(
                    text=[text] * len(images), images=images, return_tensors="np"
                )
                ids = mx.array(feed["input_ids"])
                vision = model.get_input_embeddings(
                    ids,
                    pixel_values=mx.array(feed["pixel_values"]),
                    image_grid_thw=mx.array(feed["image_grid_thw"]),
                )
                result = model.language_model(
                    ids,
                    inputs_embeds=vision.inputs_embeds,
                    position_ids=vision.position_ids,
                    logits_to_keep=1,
                )
                probs = mx.softmax(
                    result.logits[:, -1, positions].astype(mx.float32), axis=-1
                ).tolist()
                for row, p in zip(batch, probs, strict=True):
                    vector = [0.0] * (5 if kind == "menu" else len(choices))
                    for c, v in zip(choices, p, strict=True):
                        vector[c] = v
                    file.write(json.dumps({"id": row["id"], "probs": vector}) + "\n")
                file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sources", nargs="+", help="e.g. .:present fresh:menu")
    args = parser.parse_args()
    model, processor = load(str(args.model))
    mx.set_cache_limit(512 * 1024**2)
    codes = processor.tokenizer.encode
    numbers = [codes(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(x) == 1 for x in numbers)
    for v in args.sources:
        folder, kind = v.split(":")
        assert kind in ("numeric", "present", "menu")
        run(Path(folder), kind, model, processor, [x[0] for x in numbers])
