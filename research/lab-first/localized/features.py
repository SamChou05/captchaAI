"""Frozen public image features and independent preference scores."""

from pathlib import Path
import csv, sys
import numpy as np
from PIL import Image
import torch
import timm
from transformers import CLIPModel, CLIPProcessor
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def image(id):
    return Image.open(WORK / "images" / (id + ".jpg")).convert("RGB")


@torch.inference_mode()
def dino(names, weights):
    model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False)
    model.load_state_dict(load_file(weights))
    model = model.eval().to(DEVICE)
    cfg = timm.data.resolve_model_data_config(model)
    out = np.lib.format.open_memmap(
        WORK / "dino.npy", mode="w+", dtype=np.float16, shape=(len(names), 256, 384)
    )
    for i in range(0, len(names), 16):
        batch = []
        for id in names[i : i + 16]:
            rgb = image(id).resize((256, 256), Image.Resampling.BICUBIC)
            x = (np.asarray(rgb) / 255.0 - cfg["mean"]) / cfg["std"]
            batch.append(torch.tensor(x, dtype=torch.float32).permute(2, 0, 1))
        x = torch.stack(batch).to(DEVICE)
        out[i : i + len(batch)] = (
            model.forward_features(x)[:, model.num_prefix_tokens :].cpu().numpy()
        )
    out.flush()
    print("DINO", len(names), flush=True)


@torch.inference_mode()
def pickscore(names):
    processor = CLIPProcessor.from_pretrained(WORK / "pickscore", use_fast=False)
    model = (
        CLIPModel.from_pretrained(WORK / "pickscore", dtype=torch.float16)
        .eval()
        .to(DEVICE)
    )
    with (ROOT / "data/pickscore.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "score"])
        for i in range(0, len(names), 8):
            ids = names[i : i + 8]
            captions = [(WORK / "inputs" / (n + ".txt")).read_text() for n in ids]
            x = processor(
                text=captions,
                images=[image(n) for n in ids],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to(DEVICE)
            x["pixel_values"] = x["pixel_values"].half()
            out = model(**x)
            # Cosine in fp32 to avoid rounding ties between close candidates.
            a = out.image_embeds.float()
            b = out.text_embeds.float()
            score = torch.nn.functional.cosine_similarity(a, b).cpu().numpy()
            w.writerows(zip(ids, score))
    print("PickScore", len(names), flush=True)


if __name__ == "__main__" and "--fresh" in sys.argv:
    WORK = WORK / "fresh"
    names = [s["id"] for s in csv.DictReader(open(ROOT / "data/fresh_items.csv"))]
    dino(names, sys.argv[1])
elif __name__ == "__main__" and "--sdg" in sys.argv:
    WORK = WORK / "sdg"
    names = [s["id"] for s in csv.DictReader(open(ROOT / "data/sdg_items.csv"))]
    dino(names, sys.argv[1])
elif __name__ == "__main__":
    names = [s["id"] for s in csv.DictReader(open(ROOT / "data/items.csv"))]
    dino(names, sys.argv[1])
    pickscore(names)
