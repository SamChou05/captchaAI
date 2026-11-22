"""UIClip model card inference, retaining logit margins to avoid softmax saturation."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor


def windows(path):
    with Image.open(path) as image:
        ratio = image.width / image.height
        size = (int(224 * ratio), 224) if ratio > 1 else (224, int(224 / ratio))
        image = image.convert("RGB").resize(size)
    width, height = image.size
    extra = max(width, height) - 224
    steps = (extra + 223) // 224
    stride = extra // steps if extra else 224
    return [
        image.crop((x, y, x + 224, y + 224))
        for y in range(0, height - 223, stride)
        for x in range(0, width - 223, stride)
    ]


@torch.inference_mode()
def score(name):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(name, device, flush=True)
    model = CLIPModel.from_pretrained(name, local_files_only=True).eval().to(device)
    processor = CLIPProcessor.from_pretrained(
        "processor", local_files_only=True, use_fast=False
    )
    items = json.loads(Path("clean/items.json").read_text())
    paths = sorted(Path("clean/images").iterdir())
    image_features = []
    for start in range(0, len(paths), 16):
        groups = [windows(p) for p in paths[start : start + 16]]
        batch = [crop for crops in groups for crop in crops]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        features = model.get_image_features(**inputs).cpu()
        chunks = features.split([len(crops) for crops in groups])
        image_features.extend([chunk.mean(dim=0) for chunk in chunks])
    embeddings = normalize(torch.stack(image_features)).numpy()
    index = {p.name: i for i, p in enumerate(paths)}
    diff = np.stack(
        [embeddings[index[r["first"]]] - embeddings[index[r["second"]]] for r in items]
    )
    text = {}
    for quality in ("well-designed", "poor design"):
        prefix = f"ui screenshot. {quality}. "
        descriptions = [prefix + r["task"] for r in items] + [prefix]
        features = []
        for start in range(0, len(descriptions), 64):
            inputs = processor(
                text=descriptions[start : start + 64],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(device)
            features.append(model.get_text_features(**inputs).cpu())
        text[quality] = normalize(torch.cat(features)).numpy()
    good = text["well-designed"]
    margin = good - text["poor design"]
    np.savez_compressed(
        name + ".npz",
        diff=diff,
        visual=(diff @ margin[-1]),
        caption=(diff * margin[:-1]).sum(axis=1),
        caption_good=(diff * good[:-1]).sum(axis=1),
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        score(name)
