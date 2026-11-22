import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from vjepa2_core_mlx.utils.weights import load_torch_state_dict

from view import frames


def main(weights):
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)[
        "ema_encoder"
    ]
    clean = {
        k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()
    }
    net = load_torch_state_dict(None, clean, strict=True)
    net.set_dtype(mx.bfloat16)
    net.eval()
    mu = np.array([0.485, 0.456, 0.406], np.float32)
    sd = np.array([0.229, 0.224, 0.225], np.float32)
    out = {}
    for r in json.loads(Path("items.json").read_text()):
        uid = r["id"]
        raw, _ = frames(uid, r["frames_used"], 16, (224, 224))
        x = ((raw.astype(np.float32) / 255 - mu) / sd).transpose(3, 0, 1, 2)[None]
        pool = (
            net(mx.array(x.copy()).astype(mx.bfloat16)).astype(mx.float32).mean(axis=1)
        )
        out[uid] = np.array(pool[0])
    np.savez_compressed("embeddings.npz", **out)


if __name__ == "__main__":
    main(sys.argv[1])
