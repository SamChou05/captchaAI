"""Spatial features of an ordinary photo, without removal judgments."""

from pathlib import Path
import time
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from features import models, normalize
from scipy.ndimage import gaussian_filter, sobel


def gray_features(im):
    a = np.asarray(im.resize((96, 96)), np.float32) / 255
    mean = a.mean(2)
    local = gaussian_filter(mean, 2)
    detail = np.abs(mean - local)
    grad = np.hypot(sobel(mean, axis=0), sobel(mean, axis=1))
    chroma = a.max(2) - a.min(2)
    distant = np.abs(a - gaussian_filter(a, (6, 6, 0))).mean(2)
    return (
        np.stack([mean, detail, grad, chroma, distant], -1)
        .reshape(24, 4, 24, 4, -1)
        .mean((1, 3))
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    uni, dino = models()
    uni = uni.to("mps")
    dino = dino.to("mps")
    paths = sorted(Path("ALLSTIMULI").glob("*.jpeg"))
    v, u = np.mgrid[:24, :24] / 23
    border = np.minimum.reduce([v, u, 1 - v, 1 - u])
    coord = np.stack(
        [u, v, abs(u - 0.5), abs(v - 0.5), border, np.hypot(v - 0.5, u - 0.5)], -1
    )
    out = Path("vision")
    out.mkdir(exist_ok=True)
    tic = time.monotonic()
    for start in range(0, len(paths), 4):
        batch = paths[start : start + 4]
        dest = [out / (x.stem + ".npz") for x in batch]
        if all(x.is_file() for x in dest):
            continue
        ims = [Image.open(path).convert("RGB") for path in batch]
        z = uni(
            normalize(ims, (384, 288)).to("mps")[:, None],
            target_size=(24, 24),
            source="SALICON",
        )
        z = z.exp().reshape(-1, 24, 24, 1).cpu().numpy()
        hidden = dino(normalize(ims, (336, 336)).to("mps")).last_hidden_state
        cls = hidden[:, :1]
        tok = hidden[:, 1:]
        sim = F.cosine_similarity(tok, cls, dim=-1)
        features = (
            F.normalize(tok, dim=-1).reshape(len(batch), 24, 24, -1).cpu().numpy()
        )
        sim = sim.reshape(len(batch), 24, 24, 1).cpu().numpy()
        for ix, p in enumerate(dest):
            basic = np.concatenate(
                [z[ix] * 576, sim[ix], coord, gray_features(ims[ix])], -1
            )
            np.savez(
                p, base=basic.astype(np.float16), hidden=features[ix].astype(np.float16)
            )
        if start % 100 == 0:
            print(start, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
