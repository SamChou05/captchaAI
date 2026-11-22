"""Prepare study.npz with the original six kernels, DreamSim and DINOv3."""

import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import timm
import torch
from dreamsim import dreamsim
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import download, main

RELEASE = "https://github.com/ssundaram21/dreamsim/releases/download"
CHECKPOINTS = {
    "dream": (
        "ensemble",
        "0.2.0",
        "7455248e4e125ef76c316cd5c24f3d84329475876a0feed4fdc00fcd498747e4",
    ),
    "dream_dino": (
        "dinov2_vitb14",
        "0.2.1",
        "1b0e9daa8f130545ecf03817fa91d7e67716db7bd0f94d3c348954489accc1cd",
    ),
    "dream_syn": (
        "synclr_vitb16",
        "0.2.1",
        "541cdef0b6a6026fcbb779d66f6d3401858d6642325050cd7e2501a40b5a907f",
    ),
}
BACKBONES = {
    "dino": (
        "7c446df5b9f45747937fb0d72314eb9f7b66930a",
        "3c65181860269457eed8367f313a5a6d695951dd985750a940722de2175a05ff",
    ),
    "dinov2": (
        "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
        "04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48",
    ),
}
DINO3 = "vit_small_patch16_dinov3.lvd1689m"
DINO3_REV = "3bf4720a82ec2066db88137180ff1f83a675cef0"
DINO3_HASH = "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"


def extract(cache, dest, name, url, sha):
    archive = cache / (name + ".zip")
    download(archive, url, sha)
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest)


def dream_model(folder, variant):
    # DreamSim calls torch.hub for a second copy of the DINO backbone.
    # Direct those calls to pinned source and the weights in its release.
    load = torch.hub.load

    def backbone(repo, name):
        family = repo.split("/")[-1].split(":")[0]
        rev, _ = BACKBONES[family]
        model = load(
            str(folder / f"{family}-{rev}"), name, source="local", pretrained=False
        )
        state = torch.load(
            folder / f"{name}_pretrain.pth", map_location="cpu", weights_only=True
        )
        if family == "dino":
            state = {
                k.removeprefix("backbone."): v
                for k, v in state["teacher"].items()
                if k.startswith("backbone.")
            }
        model.load_state_dict(state)
        return model

    old_dir = torch.hub.get_dir()
    try:
        with patch.object(torch.hub, "load", backbone):
            return dreamsim(device="cpu", cache_dir=str(folder), dreamsim_type=variant)
    finally:
        torch.hub.set_dir(old_dir)


@torch.no_grad()
def encode(root, images):
    cache = root.resolve() / "perceptual"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        folder = Path(tmp)
        for key, (rev, sha) in BACKBONES.items():
            extract(
                cache,
                folder,
                key,
                f"https://codeload.github.com/facebookresearch/{key}/zip/{rev}",
                sha,
            )
        for name, (variant, version, sha) in CHECKPOINTS.items():
            url = f"{RELEASE}/v{version}-checkpoints/dreamsim_{variant}_checkpoint.zip"
            extract(cache, folder, name, url, sha)
            model, preprocess = dream_model(folder, variant)
            batches = torch.cat([preprocess(im) for im in images]).split(16)
            yield name, torch.cat([model.embed(x) for x in batches]).numpy()
    path = cache / "dino3.safetensors"
    download(
        path,
        f"https://huggingface.co/timm/{DINO3}/resolve/{DINO3_REV}/model.safetensors",
        DINO3_HASH,
    )
    model = timm.create_model(DINO3, pretrained=False).eval()
    model.load_state_dict(load_file(path))
    cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**cfg, is_training=False)
    batches = torch.stack([transform(im) for im in images]).split(16)
    yield "dino3", torch.cat([model(x) for x in batches]).numpy()


if __name__ == "__main__":
    main(extra_encoder=encode)
