"""Fixed image-only factors for a reference and two candidate edits."""

import json
from pathlib import Path
from unittest.mock import patch

import lpips
import numpy as np
import timm
import torch
from DISTS_pytorch import DISTS
from PIL import Image
from rqi import RQI

root = Path(__file__).resolve().parent
torch.set_num_threads(3)
device = "mps" if torch.backends.mps.is_available() else "cpu"
# RQI's full checkpoint includes its ViT, so avoid a redundant backbone download.
factory = timm.create_model


def empty(name, **kwargs):
    return factory(name, pretrained=False)


with patch("timm.create_model", empty):
    rqi = RQI(pretrained=False).model
rqi.load_state_dict(torch.load("rqi_weights.pt", weights_only=True, map_location="cpu"))
rqi.eval().to(device)
alex = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
dists = DISTS(load_weights=False).eval().to(device)
dists.load_state_dict(torch.load("deps/weights.pt", map_location="cpu"), strict=False)


def read(file):
    with Image.open(file) as img:
        arr = np.asarray(
            img.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()).to(device) / 255


def crops(img):
    return (
        torch.stack(
            [
                img[:, y : y + 224, x : x + 224]
                for y, x in [(16, 16), (0, 0), (0, 32), (32, 0), (32, 32)]
            ]
        )
        * 2
        - 1
    )


out = {}
for row in json.loads((root / "labels.json").read_text()):
    key = row["sample_id"]
    imgs = [read(root / "images" / f"{key}_{i}.png") for i in range(3)]
    scores = []
    for candidate in imgs[1:]:
        with torch.inference_mode():
            ref = imgs[0]
            scores.append(
                [
                    rqi(crops(candidate), crops(ref)).mean().item(),
                    -alex(ref[None], candidate[None], normalize=True).item(),
                    -dists(ref[None], candidate[None]).item(),
                ]
            )
    out[key] = scores
    (root / "metrics.json").write_text(json.dumps(out))
    print(len(out), flush=True)
