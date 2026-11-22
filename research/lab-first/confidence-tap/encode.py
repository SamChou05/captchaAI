"""Extract frozen image features from the actual phase-noise stimuli."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms

SHA = "56df97c299afea2ffa1eb90f866e8a290f452e227e732fef32a9eb9e8b52027f"


@torch.inference_mode()
def main(weights, levels):
    with open(weights, "rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == SHA
    torch.set_num_threads(2)
    model = timm.create_model(
        "vit_large_patch16_dinov3_qkvb", pretrained=False, num_classes=0, img_size=224
    )
    model.load_state_dict(load_file(weights))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device, dtype=torch.bfloat16).eval()
    prep = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    for level in levels:
        paths = sorted((Path("images") / level).glob("*.png"))
        assert len(paths) == 1125
        vectors = []
        for i in range(0, len(paths), 12):
            imgs = torch.stack(
                [prep(Image.open(p).convert("RGB")) for p in paths[i : i + 12]]
            )
            tokens = model.forward_features(
                imgs.to(device, dtype=torch.bfloat16)
            ).float()
            v = torch.stack(
                [tokens[:, 0], tokens[:, model.num_prefix_tokens :].mean(axis=1)],
                axis=1,
            )
            vectors.extend(v.cpu().numpy().astype("float16"))
        out = "features" + level + ".npz"
        np.savez_compressed(out, names=[p.stem for p in paths], v=vectors)
        print(out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
