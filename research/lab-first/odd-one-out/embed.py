"""CPU-only feature extraction using official AligNet and timm DINOv3."""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def load_image(file, size):
    with Image.open(file) as image:
        return (
            np.asarray(
                image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR),
                np.float32,
            )
            / 255
        )


def alignet(model):
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    network = tf.saved_model.load(str(model))
    f = network.signatures["serving_default"]

    def execute(images):
        out = f(images=tf.constant(images))
        return dict(
            pre=out["pre_logits"].numpy(),
            triplet=out["triplet_logits"].numpy(),
            middle=out["layer_6"].numpy().mean(axis=1),
        )

    return execute, 224


def dino(model):
    import timm
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(3)
    m = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False)
    m.load_state_dict(load_file(model))
    m.eval()
    cfg = timm.data.resolve_model_data_config(m)
    mean = torch.tensor(cfg["mean"])[None, :, None, None]
    std = torch.tensor(cfg["std"])[None, :, None, None]

    @torch.no_grad()
    def execute(images):
        x = torch.from_numpy(images).permute(0, 3, 1, 2)
        h = m.forward_features((x - mean) / std)
        return dict(
            cls=h[:, 0].numpy(), patch=h[:, m.num_prefix_tokens :].mean(dim=1).numpy()
        )

    return execute, 256


def main(name, model):
    forward, size = {"vit": alignet, "dino": dino}[name](model)
    out = Path("vectors") / name
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in sorted(Path("photos").iterdir()):
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        dst = out / (sha + ".npz")
        if not dst.exists():
            jobs.append((p, dst))
    start = time.monotonic()
    for pos in range(0, len(jobs), 8):
        batch = jobs[pos : pos + 8]
        h = forward(np.stack([load_image(p, size) for p, dst in batch]))
        for i, (p, dst) in enumerate(batch):
            np.savez(dst, **{k: v[i] for k, v in h.items()})
        if pos % 80 == 0:
            print(name, pos, len(jobs), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
