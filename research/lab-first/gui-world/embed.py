"""DINOv3 similarities from the same image tiles as the screenshot judge."""

import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms as T


@torch.inference_mode()
def main(weights):
    model = timm.create_model(
        "vit_large_patch16_dinov3_qkvb",
        pretrained=False,
        num_classes=0,
        img_size=(224, 384),
    )
    model.load_state_dict(load_file(weights))
    model.to(device="mps", dtype=torch.bfloat16).eval()
    cfg = timm.data.resolve_model_data_config(model)
    transform = T.Compose(
        [
            T.Resize((224, 384), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(cfg["mean"], cfg["std"]),
        ]
    )
    hashes = json.loads(Path("digests.json").read_text())
    unique = {digest: path for path, digest in hashes.items()}
    keys = sorted(unique)
    vectors = {}
    for i in range(0, len(keys), 8):
        names = keys[i : i + 8]
        batch = torch.stack(
            [
                transform(Image.open(Path("tiles") / unique[k]).convert("RGB"))
                for k in names
            ]
        )
        features = model.forward_features(
            batch.to(device="mps", dtype=torch.bfloat16)
        ).float()
        patch = torch.nn.functional.normalize(
            features[:, model.num_prefix_tokens :], dim=-1
        )
        pool = patch.mean(dim=1)
        for k, f in zip(names, pool.cpu().numpy(), strict=True):
            vectors[k] = f

    def get(path):
        return vectors[hashes[path]]

    def sim(x, y):
        return float(np.dot(x, y) / (1e-12 + np.linalg.norm(x) * np.linalg.norm(y)))

    rows = json.loads(Path("manifest.json").read_text())
    out = {}
    for r in rows:
        start, end = map(get, r["reference"])
        for method in ["direct", "mark"]:
            a, b = map(get, r[method])
            out[r["id"] + ":" + method] = {
                "dino_after": sim(end, b),
                "dino_delta": sim(end - start, b - a),
                "dino_change": 1 - sim(a, b),
            }
    Path("dino.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
