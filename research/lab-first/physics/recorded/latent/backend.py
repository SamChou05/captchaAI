"""Frozen inference helpers extracted from the adjacent physics study."""

from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import VJEPA2Model


def extract(path):
    name = path.stem
    dst = Path("frames") / (name + ".npy")
    if dst.is_file():
        return
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        count = stream.frames
        assert count >= 16
        ids = np.linspace(0, count - 1, 49, dtype=int)
        target = set(ids)
        selected = {}
        for index, frame in enumerate(video.decode(stream)):
            if index in target:
                im = frame.to_image().resize((256, 256), Image.Resampling.BILINEAR)
                selected[index] = np.asarray(im)
    assert set(selected) == target
    tmp = Path("frames") / ("_" + name + ".npy")
    np.save(tmp, np.stack([selected[k] for k in ids]))
    tmp.replace(dst)


def setup(checkpoint):
    torch.set_num_threads(1)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = (
        VJEPA2Model.from_pretrained(
            checkpoint,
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


def cosine(lhs, rhs):
    return float((lhs * rhs).sum()) / max(
        1e-12, np.linalg.norm(lhs.ravel()) * np.linalg.norm(rhs.ravel())
    )
