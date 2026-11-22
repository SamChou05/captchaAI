"""Grounding DINO confidence that any instance matches the original term."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


def run(path):
    torch.set_num_threads(2)
    device = "mps"
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    proc.image_processor.size = {"shortest_edge": 576, "longest_edge": 576}
    model = (
        AutoModelForZeroShotObjectDetection.from_pretrained(
            path, local_files_only=True, disable_custom_kernels=True
        )
        .to(device)
        .eval()
    )
    with torch.inference_mode():
        for gen in ["dalle_3", "imagen_c"]:
            by = defaultdict(list)
            for r in map(
                json.loads, Path(gen + "_manifest.jsonl").read_text().splitlines()
            ):
                term = (
                    r["question"]
                    .removeprefix("How many ")
                    .removesuffix(" are in the image?")
                )
                # Singularize the query's terminal noun for open-vocabulary detection.
                term = (
                    term.replace("flies", "fly")
                    .replace("lychees", "lychee")
                    .replace("leaves", "leaf")
                )
                term = term.removesuffix("s")
                by[term].append(r)
            with Path("ground_" + gen + ".jsonl").open("w") as f:
                for term, items in by.items():
                    active = [
                        k + 1
                        for k in range(
                            len(
                                proc.tokenizer(term, add_special_tokens=False).input_ids
                            )
                        )
                    ]
                    for start in range(0, len(items), 4):
                        rows = items[start : start + 4]
                        text = term + "."
                        imgs = [
                            Image.open("images/" + v["md5"] + ".png").convert("RGB")
                            for v in rows
                        ]
                        inputs = proc(
                            images=imgs, text=[text] * len(rows), return_tensors="pt"
                        ).to(device)
                        values = model(**inputs).logits[:, :, active].sigmoid().cpu()
                        for v, r in zip(values, rows):
                            print(
                                json.dumps(
                                    {
                                        "id": r["id"],
                                        "any": v.max().item(),
                                        "all": v.min(dim=-1).values.max().item(),
                                    }
                                ),
                                file=f,
                                flush=True,
                            )


if __name__ == "__main__":
    run(sys.argv[1])
