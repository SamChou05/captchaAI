"""Frozen label-free whole photo and candidate representations, cached only in scratch."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms as T

ROOT = Path("..")
WEIGHT_SHA = "56df97c299afea2ffa1eb90f866e8a290f452e227e732fef32a9eb9e8b52027f"
G = 24
V, U = (np.mgrid[:G, :G] + 0.5) / G
OFFSET = np.stack(
    [
        U,
        V,
        abs(U - 0.5),
        abs(V - 0.5),
        np.hypot(U - 0.5, V - 0.5),
        np.minimum.reduce([U, V, 1 - U, 1 - V]),
    ],
    axis=-1,
).reshape(-1, 6)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def proposal(mask, point):
    px, py = point
    v, u = np.where(mask)
    if len(v):
        x0, x1 = u.min() / 96, (u.max() + 1) / 96
        y0, y1 = v.min() / 96, (v.max() + 1) / 96
    else:
        x0 = x1 = px
        y0 = y1 = py
    w, h = x1 - x0, y1 - y0
    cx, cy = (x1 + x0) / 2, (y1 + y0) / 2
    length = np.clip(1.25 * max(w, h), 0.25, 1.0)
    left, top = np.clip([cx - length * 0.5, cy - length * 0.5], 0, 1 - length)
    area = mask.reshape(24, 4, 24, 4).mean((1, 3)).ravel()
    rad = ((U - px) ** 2 + (V - py) ** 2).ravel()
    focal = np.exp(-rad / (2 * (1.0 / 24) ** 2))
    focal /= focal.sum()
    region = area / area.sum() if area.sum() else focal
    geometry = [px, py, min(px, py, 1 - px, 1 - py), area.mean(), w, h]
    return (left, top, left + length, top + length), np.stack([region, focal]), geometry


def load(root, slot):
    opt = np.load(root / "options.npz")
    masks = np.load(root / "segments.npz")
    assert np.array_equal(opt["ids"], masks["ids"])
    stems = json.loads((root / "map.json").read_text())
    return (
        opt["ids"],
        [stems[k] for k in opt["ids"]],
        opt["points"][:, slot],
        masks["auto"][:, slot],
    )


def group(name, model, prep, device):
    ids, stems, points, masks = load(
        ROOT if name == "source" else ROOT / name, 6 if name == "source" else 0
    )
    project = (
        np.random.default_rng(9748).standard_normal((1024, 128)).astype(np.float32)
    )
    views = []
    patches = []
    loc = []
    geo = []
    for start in range(0, len(ids), 4):
        batch = []
        features = []
        for i in range(start, min(start + 4, len(ids))):
            photo = Image.open(ROOT / "ALLSTIMULI" / (stems[i] + ".jpeg")).convert(
                "RGB"
            )
            crop, weights, geom = proposal(masks[i], points[i])
            box = tuple(np.round(np.array(crop) * np.tile(photo.size, 2)).astype(int))
            batch.extend([prep(photo), prep(photo.crop(box))])
            features.append((weights, geom))
        tensor = torch.stack(batch).to(device, dtype=torch.bfloat16)
        out = model.forward_features(tensor).float().cpu().numpy()
        assert out.shape[1] == model.num_prefix_tokens + 24 * 24
        for j, (weights, geom) in enumerate(features):
            full, crop = out[2 * j : 2 * j + 2]
            global_vec = unit(full[0])
            patch = unit(full[model.num_prefix_tokens :])
            local = unit(weights @ patch)
            views.append(np.vstack([global_vec, unit(crop[0]), local]))
            sim = patch @ global_vec
            patches.append(
                np.column_stack([patch @ project, OFFSET, sim]).astype("float16")
            )
            loc.append(weights)
            geo.append([*geom, local[0] @ global_vec, local[1] @ global_vec])
        if start % 64 == 0:
            print(name, start, flush=True)
    np.savez(
        name + "_vision.npz",
        ids=ids,
        views=np.array(views, dtype="float16"),
        patches=np.stack(patches),
        location=np.array(loc, dtype="float32"),
        geometry=np.array(geo),
    )


@torch.inference_mode()
def main(weights, names):
    with open(weights, "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == WEIGHT_SHA
    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = timm.create_model(
        "vit_large_patch16_dinov3_qkvb", pretrained=False, num_classes=0, img_size=384
    )
    model.load_state_dict(load_file(weights))
    model.to(device, dtype=torch.bfloat16).eval()
    prep = T.Compose(
        [
            T.Resize((384, 384)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    for name in names:
        group(name, model, prep, device)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
