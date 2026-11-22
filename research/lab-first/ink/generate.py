"""Local synthetic controls trained on the same preexisting shapes as the recognizer."""

import json

import numpy as np
import torch
from scipy.fft import dct, idct

from prepare import ALPHABETS, WORK, partition, sample

SEED = 766
PER_CLASS = 56
REGIMES = {"bank": ["google"], "public": ["google", "pooled"], "stock": ["google", "pooled", "history"]}


def load(name):
    rows = []
    for k in ["google", "hwrt", "uji"]:
        rows += json.loads((WORK / (k + ".json")).read_text())
    labels = ALPHABETS[name]
    if name == "uji":
        # Only one of 20 prospective donor writers used one stroke for 7.
        labels = [x for x in labels if x != "7"]
    return labels, [r for r in partition(rows, name) if r["label"] in labels]


def matrix(rows, labels):
    return np.array([r["points"] for r in rows]), np.array([labels.index(r["label"]) for r in rows])


def elastic(x, rng):
    coords = x.copy()
    # Smooth spatial deformation with affine rotation, shear and scaling.
    coords += x @ rng.normal(0, 0.12, (2, 2))
    params = rng.normal(0, 0.045, (4, 2))
    coords += np.column_stack([np.sin(np.pi * x), np.cos(np.pi * x)]) @ params
    return sample(coords)


def augment(x, y, labels):
    rng = np.random.default_rng(SEED)
    unique = [np.where(y == j)[0] for j in range(int(y.max()) + 1)]
    return np.stack([elastic(x[rng.choice(unique[j])], rng) for j in labels])


def flow(x, y, labels):
    # Linear flow matching in the first 16 DCT modes of 48 arc-length points.
    # Normalize components by a training-only scale floor for high modes.
    torch.manual_seed(SEED)
    modes = 16
    coef = dct(x, axis=1, norm="ortho")[:, :modes, :].reshape(len(x), -1)
    scale = np.maximum(coef.std(0), 0.13)
    data = torch.tensor(coef / scale, dtype=torch.float32)
    num = int(y.max()) + 1
    cat = torch.eye(num)[y]
    prob = torch.tensor(1 / np.bincount(y)[y])
    nn = torch.nn
    net = nn.Sequential(
        nn.Linear(2 * modes + num + 3, 192),
        nn.SiLU(),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Linear(192, 2 * modes),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    steps = 4500
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)

    def velocity(z, c, t):
        val = torch.cat([z, 3 * c, t, torch.sin(t * np.pi), torch.cos(t * np.pi)], 1)
        return net(val)

    for _ in range(steps):
        idx = torch.multinomial(prob, 128, replacement=True)
        target = data[idx]
        source = torch.randn_like(target)
        t = torch.rand(128, 1)
        pred = velocity(source * (1 - t) + target * t, cat[idx], t)
        loss = (pred - target + source).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lr.step()
    cond = torch.eye(num)[labels]
    with torch.inference_mode():
        z = torch.randn((len(labels), 2 * modes))
        for j in range(40):
            z += velocity(z, cond, torch.full((len(labels), 1), j / 40)) / 40
    traces = idct((z.numpy() * scale).reshape(-1, modes, 2), n=48, axis=1, norm="ortho")
    return np.stack([sample(t) for t in traces])


def main():
    torch.set_num_threads(1)
    for name in ALPHABETS:
        labels, rows = load(name)
        for regime, roles in REGIMES.items():
            base = [r for r in rows if r["role"] in roles and r["points"]]
            x, y = matrix(base, labels)
            request = np.repeat(np.arange(len(labels)), PER_CLASS)
            distorted = augment(x, y, request)
            generated = flow(x, y, request)
            assert np.isfinite(generated).all()
            np.savez_compressed(WORK / f"{name}_{regime}.npz", y=request, elastic=distorted, flow=generated)
            print(name, regime, len(base), len(generated), flush=True)


if __name__ == "__main__":
    main()
