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
def main(path):
    model = timm.create_model(
        "vit_large_patch16_dinov3_qkvb", num_classes=0, pretrained=False, img_size=384
    )
    model.load_state_dict(load_file(path), strict=True)
    model.to(device="mps", dtype=torch.bfloat16).eval()
    cfg = timm.data.resolve_model_data_config(model)
    preprocess = T.Compose(
        [
            T.Resize((384, 384), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(cfg["mean"], cfg["std"]),
        ]
    )
    rows = json.loads(Path("manifest.json").read_text())
    out = np.lib.format.open_memmap(
        "features.npy", mode="w+", dtype=np.float16, shape=(len(rows), 576, 1024)
    )
    for i in range(0, len(rows), 4):
        imgs = [
            preprocess(Image.open("images/" + r["id"] + ".png").convert("RGB"))
            for r in rows[i : i + 4]
        ]
        x = torch.stack(imgs).to(device="mps", dtype=torch.bfloat16)
        patches = model.forward_features(x)[:, model.num_prefix_tokens :].float()
        patches = torch.nn.functional.normalize(patches, dim=-1)
        out[i : i + len(imgs)] = patches.cpu().numpy()
        print(i, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
