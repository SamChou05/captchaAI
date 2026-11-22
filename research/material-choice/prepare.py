"""Fetch the original releases and compute visual features in an external directory."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file
from torchvision.models import resnet18
from torchvision.transforms import functional as tf
from transformers import (
    CLIPVisionConfig,
    CLIPVisionModelWithProjection,
    Dinov2Config,
    Dinov2Model,
)

OSF = "https://osf.io/download"
RAW_LIST = (
    "https://api.osf.io/v2/nodes/5gr73/files/osfstorage/6761f277f6c3ed48bca33a65/"
    "?page%5Bsize%5D=100"
)
COMMIT = "e5fccab94462f8b245e29818a31e83253369db6e"
LAGUNAS = (
    f"https://codeload.github.com/mlagunas/material-appearance-similarity/zip/{COMMIT}"
)
HF = "https://huggingface.co"
DINO = f"{HF}/facebook/dinov2-small/resolve/main"
CLIP = f"{HF}/openai/clip-vit-base-patch32/resolve/main"
SIGLIP = "vit_base_patch16_siglip_224.v2_webli"
FILES = {
    "stuff.zip": (
        f"{OSF}/b73xv/",
        "8328ebabb32341efe0ab0975caadbf45a598e7435e8c9f168c59c64a676c0657",
    ),
    "train_90.txt": (
        f"{OSF}/m437z/",
        "35552c77d8344b939f8f611580e79caa208f4b399926fc0b30a811d56e5f82fd",
    ),
    "test_10.txt": (
        f"{OSF}/35qsb/",
        "4357ca40a5f92f5983fcd132d3bcbc192b4d65e3c54083b04c4a2c18fd57e520",
    ),
    "lagunas.zip": (
        LAGUNAS,
        "13a5227f8fc0b767366242f76eaea05b6d9ffa7d378dcf8fea7880097cc39e69",
    ),
    "dino.json": (
        f"{DINO}/config.json",
        "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    ),
    "dino.safetensors": (
        f"{DINO}/model.safetensors",
        "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
    ),
    "clip.json": (
        f"{CLIP}/config.json",
        "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
    ),
    "clip.bin": (
        f"{CLIP}/pytorch_model.bin",
        "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    ),
    "siglip2.safetensors": (
        f"{HF}/timm/{SIGLIP}/resolve/main/model.safetensors",
        "9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494",
    ),
    "resnet18.pth": (
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    ),
}
CURL = ["curl", "-fsSL", "--retry", "2", "--max-time", "300"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(path, url, expected):
    if path.exists() and digest(path) == expected:
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        part = Path(temp) / "download"
        subprocess.run([*CURL, url, "-o", str(part)], check=True)
        if digest(part) != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
        part.replace(path)


def fetch(root):
    files = FILES.copy()
    batches = json.loads(subprocess.check_output([*CURL, RAW_LIST]))["data"]
    assert len(batches) == 38
    raw_paths = []
    for batch in batches:
        attr = batch["attributes"]
        name = Path(attr["name"]).name
        files[name] = (batch["links"]["download"], attr["extra"]["hashes"]["sha256"])
        raw_paths.append(root / name)
    with ThreadPoolExecutor(4) as executor:
        futures = [
            executor.submit(download, root / name, *spec)
            for name, spec in files.items()
        ]
        for future in futures:
            future.result()
    return raw_paths


def timing(paths):
    rows = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as f:
            rows.extend(
                list(map(int, row["Answer.RT"].split())) for row in csv.DictReader(f)
            )
    ms = np.array(rows)
    assert ms.shape == (93535, 20)
    return {
        "trials": ms.size,
        "batches": len(ms),
        "median_ms": float(np.median(ms)),
        "q25_ms": float(np.percentile(ms, 25)),
        "q75_ms": float(np.percentile(ms, 75)),
        "first_in_batch_median_ms": float(np.median(ms[:, 0])),
    }


def read_images(archive, paths, password=None):
    images = []
    for path in paths:
        with Image.open(io.BytesIO(archive.read(path, pwd=password))) as im:
            images.append(im.convert("RGB"))
    return images


def sources(root):
    arrays = {}
    with zipfile.ZipFile(root / "stuff.zip") as z:
        names = sorted(
            (s for s in z.namelist() if s.endswith(".jpg")),
            key=lambda s: int(Path(s).stem),
        )
        assert [int(Path(s).stem) for s in names] == list(range(1, 601))
        # Public archive password, subject to the authors' research-only license.
        images = read_images(z, names, b"stuff4all")
        arrays["stuff_names"] = np.array([Path(s).parent.name for s in names])
    arrays["stuff_votes"] = np.concatenate(
        [np.loadtxt(root / p, dtype=np.int32) for p in ["train_90.txt", "test_10.txt"]]
    )
    assert arrays["stuff_votes"].shape == (1739848, 3)
    with zipfile.ZipFile(root / "lagunas.zip") as z:
        prefix = f"material-appearance-similarity-{COMMIT}/data"
        names = sorted(
            s
            for s in z.namelist()
            if s.startswith(prefix + "/havran1_ennis_298x298_LDR/")
            and s.endswith(".jpg")
        )
        assert len(names) == 100
        images.extend(read_images(z, names))
        arrays["lagunas_names"] = np.array([Path(s).stem for s in names])
        for split in ["train", "test"]:
            records = json.loads(z.read(f"{prefix}/answers_processed_{split}.json"))
            arrays[split] = np.column_stack((records["answers"], records["agreement"]))
    return arrays, images


def network(root, name):
    if name == "dino":
        model = Dinov2Model(Dinov2Config.from_json_file(root / "dino.json"))
        state = load_file(root / "dino.safetensors")
    elif name == "clip":
        config = json.loads((root / "clip.json").read_text())["vision_config"]
        model = CLIPVisionModelWithProjection(CLIPVisionConfig(**config))
        weights = torch.load(root / "clip.bin", weights_only=True, map_location="cpu")
        state = {k: weights[k] for k in model.state_dict()}
    elif name == "siglip2":
        model = timm.create_model(SIGLIP, pretrained=False)
        state = load_file(root / "siglip2.safetensors")
    else:
        model = resnet18()
        state = torch.load(root / "resnet18.pth", weights_only=True, map_location="cpu")
    model.load_state_dict(state)
    if name == "resnet":
        model.fc = torch.nn.Identity()
    return model.eval()


def neural_features(name, model, batch):
    if name == "siglip2":
        return model(2 * batch - 1)
    if name == "clip":
        batch = tf.normalize(
            batch,
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        )
        return model(batch).image_embeds
    batch = tf.normalize(batch, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if name == "dino":
        return model(batch).pooler_output
    if name == "resnet":
        return model(batch)
    x = model.maxpool(model.relu(model.bn1(model.conv1(batch))))
    grams = []
    for layer in [model.layer1, model.layer2]:
        x = layer(x)
        y = x.flatten(2)
        gram = (y @ y.transpose(1, 2)).flatten(1)
        grams.append(torch.nn.functional.normalize(gram))
    return torch.cat(grams, 1)


def color(image):
    bins = np.asarray(image, dtype=int).reshape(-1, 3) // 64
    return np.sqrt(np.bincount(bins @ [16, 4, 1], minlength=64))


@torch.inference_mode()
def encode(root, images):
    images = [im.resize((224, 224), Image.Resampling.BICUBIC) for im in images]
    yield "color", np.array([color(im) for im in images])
    torch.set_num_threads(6)
    batches = torch.stack([tf.to_tensor(im) for im in images]).split(16)
    for name in ["dino", "clip", "siglip2", "resnet", "texture"]:
        model = network(root, name)
        yield (
            name,
            torch.cat([neural_features(name, model, x) for x in batches]).numpy(),
        )


def main(extra_encoder=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    root.mkdir(exist_ok=True, parents=True)
    paths = fetch(root)
    arrays, images = sources(root)
    arrays["timing"] = json.dumps(timing(paths))
    encoded = encode(root, images)
    if extra_encoder is not None:
        encoded = chain(encoded, extra_encoder(root, images))
    for name, x in encoded:
        x = x.astype(np.float64)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for label, emb in [("stuff", x[:600]), ("lagunas", x[600:])]:
            arrays[label + "_" + name] = emb @ emb.T
        print(f"Encoded {name}", flush=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        dest = Path(temp) / "study.npz"
        np.savez(dest, **arrays)
        dest.replace(root / "study.npz")


if __name__ == "__main__":
    main()
