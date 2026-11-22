"""Score ten matched 16-frame views per source using torchvision K400 weights."""

import argparse
import time
from pathlib import Path
from urllib.request import urlretrieve

import av
import numpy as np
import torch
from torchvision.models.video import (
    MViT_V2_S_Weights,
    R3D_18_Weights,
    mvit_v2_s,
    r3d_18,
)

from grid import digest

MODELS = {
    "r3d": (
        r3d_18,
        R3D_18_Weights.KINETICS400_V1,
        "b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d",
    ),
    "mvit": (
        mvit_v2_s,
        MViT_V2_S_Weights.KINETICS400_V1,
        "ae3be16733081f6d1cd40e4ab980ca23d6df6dc6486d15ada05a5e8ab8c9b975",
    ),
}


def load(name):
    make, weights, checksum = MODELS[name]
    path = Path(name + ".pth")
    if not path.exists():
        urlretrieve(weights.url, path)
    assert digest(path) == checksum
    model = make(weights=None)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval(), weights.transforms()


def sample(path, indices, transform):
    want, inv = np.unique(indices, return_inverse=True)
    frames = []
    with av.open(str(path)) as container:
        container.streams.video[0].codec_context.thread_count = 1
        for i, frame in enumerate(container.decode(video=0)):
            if i == want[len(frames)]:
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) == len(want):
                    break
    assert len(frames) == len(want)
    inputs = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    # Each frame's resize, crop and normalization is independent in the official transform.
    cache = transform(inputs).permute(1, 0, 2, 3)
    return (
        cache[torch.from_numpy(inv.reshape(indices.shape))]
        .permute(0, 2, 1, 3, 4)
        .contiguous()
    )


def save(name, grid, logits):
    scores = np.stack(logits)
    n = len(scores)
    info = {key: grid[key][:n] for key in ("ids", "times", "targets")}
    partial = Path(f"{name}.part.npz")
    np.savez(partial, **info, logits=scores[:, :9], uniform_logits=scores[:, 9])
    partial.replace(f"{name}.npz" if n == len(grid["ids"]) else f"{name}_progress.npz")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("videos", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, transform = load(args.name)
    dtype = torch.float16 if args.half else torch.float32
    model = model.to(device=args.device, dtype=dtype)
    grid = dict(np.load("grid.npz"))
    assert list(grid["categories"]) == MODELS[args.name][1].meta["categories"]
    results = []
    then = time.monotonic()
    for i, uid in enumerate(grid["ids"][: args.limit]):
        path = args.videos / (uid + ".mp4")
        assert digest(path) == grid["sha256"][i]
        x = sample(path, grid["indices"][i], transform)
        y = torch.cat(
            [
                model(chunk.to(device=args.device, dtype=dtype)).float().cpu()
                for chunk in torch.split(x, args.batch)
            ]
        )
        assert y.shape == (10, 400) and torch.isfinite(y).all()
        results.append(y.numpy())
        if i < 3 or (i + 1) % 10 == 0:
            print(i + 1, round(time.monotonic() - then, 1), flush=True)
    save(args.name, grid, results)


if __name__ == "__main__":
    main()
