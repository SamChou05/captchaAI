"""Run the public GAIC weights on one source and its 20 candidate boxes."""

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import rows


class Align(torch.nn.Module):
    discard = False

    def __init__(self, h, w, scale):
        super().__init__()
        self.size = h + 1
        self.scale = scale
        assert h == w

    def forward(self, feature, boxes):
        # Forward interpolation as in the legacy ROI/ROD CUDA kernels.
        assert feature.shape[0] == 1
        device = feature.device
        a = feature[0].cpu()
        _, h, w = a.shape
        left, top, right, bottom = boxes[:, 1:].cpu().T[:, :, None, None] * self.scale
        t = torch.arange(self.size) / (self.size - 1)
        px, py = t[None, None, :], t[None, :, None]
        if self.discard:
            x, y = px * (w - 1.001), py * (h - 1.001)
            ok = ~((x >= left) & (x <= right) & (y >= top) & (y <= bottom))
        else:
            x = left + (right - left + 1) * px
            y = top + (bottom - top + 1) * py
            ok = (x < w) & (y < h) & (x >= 0) & (y >= 0)
        x0, y0 = x.floor().long().clamp(0, w - 2), y.floor().long().clamp(0, h - 2)
        wx, wy = x - x0, y - y0
        u = a[:, y0, x0] * (1 - wx) + a[:, y0, x0 + 1] * wx
        v = a[:, y0 + 1, x0] * (1 - wx) + a[:, y0 + 1, x0 + 1] * wx
        values = (u * (1 - wy) + v * wy) * ok
        return F.avg_pool2d(values.permute(1, 0, 2, 3).contiguous(), 2, 1).to(device)


class Discard(Align):
    discard = True


def loaders():
    sys.path.insert(0, str(Path("gaic").resolve()))
    for key, name, cls in [("roi_align", "RoIAlign", Align), ("rod_align", "RoDAlign", Discard)]:
        path = f"untils.{key}.modules.{key}"
        mod = types.ModuleType(path)
        setattr(mod, name, cls)
        setattr(mod, name + "Avg", cls)
        sys.modules[path] = mod
    mod = types.ModuleType("thop")
    mod.profile = None
    sys.modules["thop"] = mod
    from networks.GAIC_model import build_crop_model

    out = {}
    for backbone, dim in [("mobilenetv2", 16), ("shufflenetv2", 32), ("vgg16", 32)]:
        net = build_crop_model(
            scale="multi", alignsize=9, reddim=dim, loadweight=False, model=backbone
        )
        path = f"pretrained_models/GAIC-{backbone}-reddim{dim}.pth"
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        out[backbone] = net.eval()
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    nets = loaders()
    with Path("gaic.jsonl").open("w") as out:
        for key, im, views in rows():
            w, h = im.size
            width, height = (round(t * 8 / min(im.size)) * 32 for t in im.size)
            pixels = np.asarray(im.resize((width, height), Image.Resampling.LANCZOS)) / 255
            tensor = torch.tensor(
                (pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225], dtype=torch.float32
            ).permute(2, 0, 1)[None]
            boxes = torch.tensor(
                np.array(views).reshape(1, 20, 4) * ([width / w, height / h] * 2),
                dtype=torch.float32,
            )
            scores = {
                name: net(tensor, boxes).reshape(10, 2).tolist() for name, net in nets.items()
            }
            best = int(np.mean(list(scores.values()), axis=0).min(axis=1).argmax())
            random = int.from_bytes(hashlib.sha256(("native" + key).encode()).digest(), "big") % 10
            print(
                json.dumps(
                    {
                        "key": key,
                        "size": [w, h],
                        "competitive": best,
                        "random": random,
                        "selected": sorted({best, random}),
                        **scores,
                    }
                ),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main()
