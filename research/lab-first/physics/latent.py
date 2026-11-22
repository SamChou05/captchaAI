"""Compute video prediction surprise using V-JEPA2 ViT-H encoder and predictor."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import VJEPA2Model


def setup():
    torch.set_num_threads(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = (
        VJEPA2Model.from_pretrained(
            "jepah",
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .eval()
        .to(device)
    )
    return device, net


def frame_tensor(a, device):
    # ImageNet mean/std as in the published preprocessing.
    v = torch.from_numpy(a).permute(0, 3, 1, 2).float().div(255)
    m = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    s = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((v - m) / s).half()[None].to(device)


@torch.inference_mode()
def window(net, x):
    y = net.encoder(x).last_hidden_state
    cx = net.encoder(x[:, : x.shape[1] // 2]).last_hidden_state
    cut = cx.shape[1]
    prefix = torch.arange(cut, device=x.device)[None]
    after = torch.arange(cut, y.shape[1], device=x.device)[None]
    predicted = net.predictor(
        cx, context_mask=[prefix], target_mask=[after]
    ).last_hidden_state
    assert predicted.shape == y[:, cut:].shape
    norm = F.layer_norm(y.float(), (y.shape[-1],))
    z = F.layer_norm(predicted.float(), (y.shape[-1],))
    cos = F.cosine_similarity(z, norm[:, cut:], dim=-1).mean().item()
    # Four spatial tiles per time step, for a reference-informed metric.
    d = y.shape[-1]
    pooled = (
        norm.reshape(x.shape[1] // 2, 2, 8, 2, 8, d)
        .mean(dim=(2, 4))
        .half()
        .cpu()
        .numpy()
    )
    return cos, pooled


def go(mode):
    device, model = setup()
    files = [f for f in Path("frames").glob("*.npy") if not f.name.startswith("_")]
    out = Path("latent")
    out.mkdir(exist_ok=True)
    n = 0
    if mode == "probe":
        files = files[:3]
    for f in files:
        destination = out / f"{f.stem}.npz"
        if destination.is_file():
            continue
        frames = np.load(f)
        t = time.monotonic()
        sample = frames[np.linspace(0, len(frames) - 1, 16, dtype=int)]
        score, features = window(model, frame_tensor(sample, device))
        assert np.isfinite(score)
        np.savez(destination, score=score, features=features)
        n += 1
        if n < 4 or n % 16 == 0:
            print(n, round(time.monotonic() - t, 2), flush=True)
    if mode == "all":
        chosen = {
            row[k]
            for row in json.loads(Path("panel.json").read_text())
            for k in ("a", "b")
        }
        target = Path("windows")
        target.mkdir(exist_ok=True)
        for i, k in enumerate(sorted(chosen)):
            dst = target / f"{k}.npy"
            if dst.exists():
                continue
            frames = np.load(Path("frames") / f"{k}.npy")
            values = []
            for at in range(0, 33, 8):
                sim, _ = window(model, frame_tensor(frames[at : at + 16], device))
                values.append(sim)
            np.save(dst, np.array(values))
            if i % 16 == 0:
                print("window", i, flush=True)


if __name__ == "__main__":
    go("probe" if "--probe" in sys.argv else "all")
