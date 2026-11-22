"""Cache dense RoMa v2 matches for exactly the 123 boxed household pairs."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from romav2 import RoMaV2
from subset import frame_paths, ids


def grid(pred, direction):
    key = "warp_" + direction
    overlap = pred["overlap_" + direction]
    values = torch.cat(((pred[key] + 1) / 2, overlap), dim=-1)
    reduced = F.interpolate(
        values.permute(0, 3, 1, 2).float(),
        (192, 192),
        mode="bilinear",
        align_corners=False,
    )
    field = reduced[0].permute(1, 2, 0).cpu().numpy()
    assert field.shape == (192, 192, 3) and np.isfinite(field).all()
    return field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(590)
    model = RoMaV2()
    start = time.monotonic()
    print(next(model.parameters()).device, flush=True)
    for i, key in enumerate(ids(args.source), 1):
        dest = args.output / (key + ".npz")
        if dest.exists():
            continue
        paths = frame_paths(args.source, key)
        pred = model.match(paths[0], paths[-1])
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, forward=grid(pred, "AB"), backward=grid(pred, "BA"))
        tmp.replace(dest)
        del pred
        if i < 4 or i % 5 == 0:
            print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
