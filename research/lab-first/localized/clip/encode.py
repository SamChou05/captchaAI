"""Frozen temporal features of the exact eight displayed frames, using DINOv3-S."""

from pathlib import Path
import json, sys
import numpy as np
from PIL import Image
import torch, timm
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
W = ROOT / ".work"


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    ids = json.loads((W / "ids.json").read_text())
    model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False)
    model.load_state_dict(load_file(sys.argv[1]))
    model.eval()
    cfg = timm.data.resolve_model_data_config(model)
    feats = np.lib.format.open_memmap(
        W / "tokens.npy", mode="w+", shape=(len(ids), 256, 770), dtype=np.float16
    )
    for k, id in enumerate(ids):
        pix = []
        for j in range(8):
            img = Image.open(W / "frames" / id / f"{j}.jpg").resize(
                (256, 256), Image.Resampling.BICUBIC
            )
            pix.append(np.asarray(img, dtype=np.float32) / 255)
        rgb = np.stack(pix)
        diff = np.abs(np.diff(rgb, axis=0)).mean(axis=(0, 3))
        pixel_motion = diff.reshape(16, 16, 16, 16).mean(axis=(1, 3)).ravel()
        x = ((rgb - cfg["mean"]) / cfg["std"]).transpose(0, 3, 1, 2).astype("f")
        tokens = model.forward_features(torch.from_numpy(x))[
            :, model.num_prefix_tokens :
        ].numpy()
        motion = np.sqrt(np.mean(np.diff(tokens, axis=0) ** 2, axis=(0, 2)))
        feats[k] = np.column_stack((tokens[-1], tokens.mean(0), motion, pixel_motion))
    feats.flush()
    print("encoded", len(ids), flush=True)


if __name__ == "__main__":
    main()
