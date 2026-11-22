"""Use the published PerceptCLIP-Memorability weights and image transformation."""

import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from transformers import CLIPVisionConfig, CLIPVisionModel

torch.set_num_threads(2)
device = (
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)


def model():
    s = torch.load("percept.pth", map_location="cpu", mmap=True, weights_only=True)
    prefix = "model.base_model.model."
    state = {}
    for k, v in s.items():
        if not k.startswith(prefix) or ".lora_" in k:
            continue
        if ".base_layer.weight" in k:
            root = k.split(".base_layer")[0]
            v = v + 0.5 * (
                s[root + ".lora_B.default.weight"] @ s[root + ".lora_A.default.weight"]
            )
        state[k[len(prefix) :].replace(".base_layer.", ".")] = v
    config = CLIPVisionConfig(
        **json.loads(Path("clip_config.json").read_text())["vision_config"]
    )
    config._attn_implementation = "sdpa"
    enc = CLIPVisionModel(config).vision_model
    enc.load_state_dict(state, strict=True)
    head = nn.Sequential(
        nn.Linear(1024, 768, bias=False),
        nn.Linear(768, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
    )
    for idx, key in [(0, "proj"), (1, "mlp.fc1"), (3, "mlp.fc2"), (5, "mlp.fc3")]:
        head[idx].load_state_dict({n: s[key + "." + n] for n in head[idx].state_dict()})
    return enc.eval().to(device).half(), head.eval().to(device).float()


pre = transforms.Compose(
    [
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
        ),
    ]
)


@torch.no_grad()
def run():
    enc, head = model()
    qual = sys.argv[1] if len(sys.argv) > 1 else "cat"
    if qual == "cat":
        z = zipfile.ZipFile("MemCat.zip")
        names = [
            p
            for p in z.namelist()
            if p.lower().endswith((".jpg", ".jpeg", ".png")) and "/sports/" not in p
        ]

        def read(name):
            return z.read(name)
    else:
        names = list(map(str, sorted(Path(qual).rglob("*.jpg"))))

        def read(k):
            return Path(k).read_bytes()

    print("scoring", len(names), flush=True)
    indices = np.random.default_rng(769).permutation(len(names))
    names = [names[j] for j in indices]
    out = Path(qual + "_scores")
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    for i in range(0, len(names), 48):
        ids = names[i : i + 48]
        dst = out / f"{i:05}.npz"
        if dst.exists():
            assert all(np.load(dst)["path"] == ids)
            continue
        raw = [read(p) for p in ids]
        pictures = []
        for k, p in zip(ids, raw):
            try:
                pictures.append(Image.open(io.BytesIO(p)).convert("RGB"))
            except OSError:
                with open(qual + "_excluded.txt", "a") as err:
                    err.write(k + "\n")
                pictures.append(
                    Image.new("RGB", (224, 224))
                )  # placeholder discarded using excluded list

        x = torch.stack([pre(im) for im in pictures]).to(device).half()
        vector = torch.cat([enc(pixel_values=v)[1] for v in x.split(24)]).float()
        score = head(vector).squeeze(-1).cpu().numpy()
        assert np.isfinite(score).all()
        embedding = head[0](vector).cpu().numpy().astype("float16")
        np.savez(dst, score=score, embedding=embedding, path=ids)
        if i % 480 == 0:
            print(i, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
