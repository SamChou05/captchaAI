"""Embeddings of source stills, model descriptions and original human descriptions."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def text(rows):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("mpnet")
    model = AutoModel.from_pretrained("mpnet").to("mps", dtype=torch.float32).eval()
    auto = {
        r["id"]: r["caption"]
        for r in map(json.loads, Path("captions.jsonl").read_text().splitlines())
    }
    assert len(auto) == len(rows)
    sentences = {t for r in rows for t in r["captions"]}
    sentences = sorted(sentences | set(auto.values()))
    lookup = {}
    for i in range(0, len(sentences), 16):
        s = sentences[i : i + 16]
        inp = tok(
            s, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to("mps")
        v = model(**inp).last_hidden_state
        w = inp["attention_mask"][..., None]
        pool = (v * w).sum(dim=1) / w.sum(dim=1)
        lookup.update(zip(s, pool.cpu().numpy()))
    pred = [lookup[auto[r["id"]]] for r in rows]
    oracle = [np.mean([lookup[t] for t in r["captions"]], axis=0) for r in rows]
    np.savez_compressed("text.npz", auto=pred, human=oracle)


def vision(rows, path):
    import timm
    from safetensors.torch import load_file
    from torchvision import transforms as T

    model = timm.create_model(
        "vit_large_patch16_dinov3_qkvb", pretrained=False, num_classes=0, img_size=384
    )
    model.load_state_dict(load_file(path))
    model.to("mps", dtype=torch.bfloat16).eval()
    prep = T.Compose(
        [
            T.Resize((384, 384)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    features = []
    for i in range(0, len(rows), 4):
        data = torch.stack(
            [
                prep(Image.open(f"images/{r['id']}.png").convert("RGB"))
                for r in rows[i : i + 4]
            ]
        )
        f = model.forward_features(data.to("mps", dtype=torch.bfloat16)).float()
        features.extend(f[:, 0].cpu().numpy())
    np.savez_compressed("vision.npz", vision=features)


@torch.inference_mode()
def main():
    rows = json.loads(Path("items.json").read_text())
    if sys.argv[1] == "text":
        text(rows)
    else:
        vision(rows, sys.argv[1])


if __name__ == "__main__":
    main()
