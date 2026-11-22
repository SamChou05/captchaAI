"""DINOv3-S/16 representation of each view independently of its angle or object label."""

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file


def main(packet, checkpoint, out):
    items = json.loads((packet / "manifest.json").read_text())
    model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False)
    model.load_state_dict(load_file(str(checkpoint)))
    model.eval()
    torch.set_num_threads(2)
    mean = np.array(model.pretrained_cfg["mean"], dtype="float32")
    std = np.array(model.pretrained_cfg["std"], dtype="float32")
    views = [packet / v for r in items for v in r["views"]]
    result = []
    for j in range(0, len(views), 8):
        batch = []
        for file in views[j : j + 8]:
            with Image.open(file) as im:
                image = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
            batch.append(
                ((np.array(image, np.float32) / 255 - mean) / std).transpose(2, 0, 1)
            )
        with torch.inference_mode():
            output = model(torch.from_numpy(np.stack(batch)))
            result.append(torch.nn.functional.normalize(output).numpy())
    z = np.concatenate(result).reshape(len(items), 4, -1)
    assert z.shape[2] == 384 and np.isfinite(z).all()
    np.savez_compressed(out, id=np.array([r["id"] for r in items]), features=z)
    print(z.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("packet", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    main(args.packet, args.weights, args.out)
