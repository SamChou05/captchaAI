"""Endpoint fields from the official AllTracker over the 16 gallery frames."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from subset import frame_paths, ids


def video(source, key):
    frames = []
    for name in frame_paths(source, key):
        with Image.open(name) as frame:
            frames.append(np.array(frame.convert("RGB")))
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).unsqueeze(0).float()


@torch.inference_mode()
def track(model, frames):
    # Run the published network on one complete 16-frame window.
    flows, conf, _, _ = model(frames, iters=4, is_training=False)
    h, w = frames.shape[-2:]
    dims = flows.new_tensor([w, h]).view(1, 2, 1, 1)
    offsets = flows[:, -1] / dims
    certainty = conf[:, -1].prod(1, keepdim=True)
    values = torch.cat([offsets, certainty], dim=1)
    values = F.interpolate(
        values, size=(192, 192), mode="bilinear", align_corners=False
    )
    field = values[0].permute(1, 2, 0).cpu().numpy()
    yy, xx = np.mgrid[:192, :192]
    field[:, :, 0] += (xx + 0.5) / 192
    field[:, :, 1] += (yy + 0.5) / 192
    assert (
        np.isfinite(field).all()
        and field[:, :, 2].min() >= 0
        and field[:, :, 2].max() <= 1
    )
    return field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with args.weights.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "ffd9ebcfb6d206d594b646999a150540f92c049cf9b2bf940facf7123f62aa1d"
        )
    sys.path.insert(0, str(args.repo.resolve()))
    from nets.alltracker import Net

    torch.set_num_threads(2)
    model = Net(16, init_weights=False)
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model"])
    model = model.eval().to(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for i, key in enumerate(ids(args.source), 1):
        dst = args.output / (key + ".npz")
        if dst.exists():
            continue
        frames = video(args.source, key).to(args.device)
        fwd = track(model, frames)
        bwd = track(model, frames.flip([1]))
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp, forward=fwd, backward=bwd)
        tmp.replace(dst)
        if i < 4 or i % 5 == 0:
            print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
