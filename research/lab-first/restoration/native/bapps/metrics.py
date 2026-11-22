"""Compute image-only scores. Candidate tensor shape [pair, 2, channels] in saved files."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path.cwd()
MILO = Path(os.environ.get("MILO_REPO", "milo"))
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(4)


def build(kind):
    if kind.startswith("lpips_"):
        import lpips

        model = lpips.LPIPS(net=kind.split("_")[1]).to(DEVICE).eval()

        def score(images):
            feat = model.net(model.scaling_layer(2 * images - 1))
            layers = []
            vanilla = []
            for layer, linear in zip(feat, model.lins):
                r, a, b = lpips.normalize_tensor(layer).chunk(3)
                diff = (torch.cat([r, r]) - torch.cat([a, b])).square()
                layers.append(linear(diff).mean((1, 2, 3)))
                vanilla.append(diff.sum(1).mean((1, 2)))
            return torch.stack([sum(layers), *layers, *vanilla], -1)
    elif kind == "dists":
        from DISTS_pytorch import DISTS

        model = DISTS(load_weights=False)
        model.load_state_dict(
            torch.load(os.getenv("DISTS_WEIGHTS", "local/weights.pt")), strict=False
        )
        model = model.to(DEVICE).eval()

        def score(images):
            r, a, b = images.chunk(3)
            return model(torch.cat([r, r]), torch.cat([a, b])).reshape(-1, 1)
    elif kind == "milo":
        sys.path.insert(0, str(MILO))
        from MILO_runner import MILO as Net

        os.chdir(MILO)
        model = Net().to(DEVICE).eval()
        os.chdir(HERE)

        def score(images):
            r, a, b = images.chunk(3)
            x, y = torch.cat([r, r]), torch.cat([a, b])
            return (
                ((x - y).abs() * model.mask_generator(x, y))
                .mean((1, 2, 3))
                .unsqueeze(-1)
            )
    elif kind == "pixel":
        # Image fidelity & sharpness at 3 spatial resolutions.
        def score(images):
            r, a, b = images.chunk(3)
            x, y = torch.cat([r, r]), torch.cat([a, b])
            vals = []
            dims = (1, 2, 3)
            for scale in range(3):
                dx = x[:, :, :, 1:] - x[:, :, :, :-1]
                dy = y[:, :, :, 1:] - y[:, :, :, :-1]
                vals.extend(
                    [
                        (x - y).square().mean(dims),
                        (x - y).abs().mean(dims),
                        (dx - dy).abs().mean(dims),
                        dy.abs().mean(dims),
                        dx.abs().mean(dims),
                    ]
                )
                x, y = (
                    torch.nn.functional.avg_pool2d(x, 2),
                    torch.nn.functional.avg_pool2d(y, 2),
                )
            return torch.stack(vals, -1)

    return score


@torch.inference_mode()
def main(kind):
    inputs = [np.load(n + ".npy", mmap_mode="r") for n in ["ref", "p0", "p1"]]
    score = build(kind)
    arrays = []
    before = time.perf_counter()
    for i in range(0, len(inputs[0]), 32):
        t = (
            torch.from_numpy(np.concatenate([x[i : i + 32] for x in inputs]))
            .permute(0, 3, 1, 2)
            .float()
            .to(DEVICE)
            / 255
        )
        output = score(t)
        arrays.append(torch.stack(output.chunk(2), 1).cpu().numpy())
        if i % 2048 == 0:
            print(kind, i, time.perf_counter() - before, flush=True)
    result = np.concatenate(arrays)
    assert np.isfinite(result).all()
    np.save(kind + ".npy", result)


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        main(kind)
