"""DINOv3/SigLIP2 embeddings and recognition trained on intended chair IDs."""

import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from scipy.linalg import solve

WORK = Path(".work")
SPECS = [
    ("vit_small_patch16_dinov3.lvd1689m", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ("vit_base_patch16_siglip_224.v2_webli", (0.5,) * 3, (0.5,) * 3),
]


def load_img(path):
    im = Image.open(path).convert("RGBA")
    canvas = Image.new("RGB", im.size, "white")
    canvas.paste(im, mask=im.getchannel("A"))
    canvas = canvas.resize((224, 224), Image.Resampling.BICUBIC)
    return np.asarray(canvas).transpose(2, 0, 1)


def embed(paths, spec, weight):
    name, mean, sd = spec
    model = timm.create_model(name, pretrained=False)
    model.load_state_dict(load_file(weight))
    model.eval()
    mean = torch.tensor(mean).reshape(1, 3, 1, 1)
    sd = torch.tensor(sd).reshape(1, 3, 1, 1)
    feats = []
    with torch.inference_mode():
        for idx in range(0, len(paths), 16):
            images = torch.tensor(np.stack([load_img(p) for p in paths[idx : idx + 16]]))
            values = model((images / 255.0 - mean) / sd)
            feats.append(torch.nn.functional.normalize(values, dim=1).numpy())
            if idx % 512 == 0:
                print(name, idx, flush=True)
    return np.concatenate(feats)


def run(weights):
    torch.set_num_threads(4)
    records = json.loads((WORK / "records.json").read_text())
    chairs = sorted((WORK / "chairs").glob("*.png"))
    chair_ids = [p.stem for p in chairs]
    nt = len(records)
    classes = np.array([chair_ids.index(r["target"]) for r in records])
    y = np.eye(len(chairs))[classes]
    choices = np.array([[chair_ids.index(k) for k in r["options"]] for r in records])
    paths = [WORK / "sketch" / (r["id"] + ".png") for r in records] + chairs
    # Out-of-fold estimates for calibration artists; train on all calibration
    # artists for the independent replication.
    authors = sorted({r["author"] for r in records if r["split"] == "cal"})
    fold = np.array([authors.index(r["author"]) % 5 if r["split"] == "cal" else -1 for r in records])
    results = {}
    for spec, weight, tag in zip(SPECS, weights, ("dino", "siglip")):
        feats = embed(paths, spec, weight)
        sim = (feats[:nt] @ feats.T).astype(float)
        results[tag + "_direct"] = np.take_along_axis(sim[:, nt:], choices, axis=1)
        # RBF kernel with fixed bandwidth on normalized features.
        K = np.exp(4 * (sim[:, :nt] - 1))
        scores = np.zeros_like(y)
        for f in sorted(set(fold)):
            train = (fold >= 0) & (fold != f)
            test = fold == f
            alpha = solve(K[np.ix_(train, train)] + np.eye(train.sum()) * 0.1, y[train], assume_a="pos")
            scores[test] = K[np.ix_(test, train)] @ alpha
        results[tag] = np.take_along_axis(scores, choices, axis=1)
    np.savez_compressed(
        "specialist.npz",
        ids=np.array([r["id"] for r in records]),
        **{k: v.astype("float32") for k, v in results.items()},
    )


if __name__ == "__main__":
    assert len(sys.argv) == 3, "Pass DINOv3-S and SigLIP2-B timm safetensors paths"
    run(sys.argv[1:])
