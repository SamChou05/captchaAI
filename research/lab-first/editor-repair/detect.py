"""Compute published PAL scores on original inpainted images from held-out splits."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def split_for(uid):
    name = uid + ".png"
    return next(
        p for p in (Path("test"), Path("val")) if (p / "images" / name).exists()
    )


def convert():
    if Path("prob.pth").exists():
        return
    with zipfile.ZipFile("uni.pth") as z, zipfile.ZipFile("prob.tmp", "w") as dst:
        for n in z.namelist():
            b = z.read(n)
            if n.endswith(".py"):
                b = b.replace(b'torch.device("cuda:0")', b'torch.device("cpu")')
                if n.endswith("/segmentors/encoder_decoder.py"):
                    b = b.replace(
                        b"return torch.argmax(seg_logit, 1, True)", b"return seg_logit"
                    )
            dst.writestr(n, b)
    Path("prob.tmp").replace("prob.pth")


def input_tensor(img):
    a = np.array(img, dtype="float32")
    a -= np.float32([123.675, 116.28, 103.53])
    a *= 1 / np.float32([58.395, 57.12, 57.375])
    return torch.from_numpy(a).permute(2, 0, 1)[None]


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    convert()
    models = {
        k: torch.jit.load(p, map_location="cpu").eval()
        for k, p in [("pal22", "pal22.pth"), ("pal23", "prob.pth")]
    }
    folder = Path("detected")
    folder.mkdir(exist_ok=True)
    for line in Path("manifest.jsonl").read_text().splitlines():
        uid = json.loads(line)["id"]
        out = folder / (uid + ".npz")
        if out.exists():
            continue
        with Image.open(split_for(uid) / "images" / (uid + ".png")) as im:
            x = input_tensor(im.convert("RGB"))
        scores = {}
        for k, m in models.items():
            logits = m(x)
            assert logits.shape == (1, 2, 512, 512) and torch.isfinite(logits).all()
            scores[k] = torch.softmax(logits, dim=1)[0, 1].numpy()
        np.savez(out, **scores)
        print(uid, flush=True)


SIZE = 102


@torch.inference_mode()
def click_locations():
    torch.set_num_threads(3)
    convert()
    model = torch.jit.load("prob.pth", map_location="cpu").eval()
    out = Path("copal.jsonl")
    done = (
        {json.loads(s)["id"] for s in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    with out.open("a") as f:
        for file in sorted(Path("coimages").glob("*.png")):
            if file.stem in done:
                continue
            im = Image.open(file).convert("RGB").resize((512, 512))
            p = model(input_tensor(im)).softmax(1)[0, 1].numpy()
            z = np.pad(p.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
            mass = (
                z[SIZE:, SIZE:]
                - z[SIZE:, :-SIZE]
                - z[:-SIZE, SIZE:]
                + z[:-SIZE, :-SIZE]
            )
            y, x = np.unravel_index(np.argmax(mass), mass.shape)
            print(
                json.dumps(
                    {
                        "id": file.stem,
                        "point": [(x + SIZE / 2) / 512, (y + SIZE / 2) / 512],
                    }
                ),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    if "--co" in sys.argv:
        click_locations()
    else:
        main()
