"""Rebuild the small derived metric table from the released OOD images."""

import csv
import gzip
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import REV, ROOT

REPO = "casyssong/RefSR-18K"
HF = "https://huggingface.co"
MILO = "https://raw.githubusercontent.com/ugurcogalan06/MILO/a9893551ccecbf25da4ad91e39829697eae51cc0/"
WEIGHTS = {
    "MILO_runner.py": "a0548830e40c42e23c6ef015a09d20caebc66003e237aa1433697685ebf10fb2",
    "weights/MILO.pth": "a1d66a7e0ebe0f839564ad70160ffdec709708f0b9a7dd03b19c0bee90d31f79",
}
NAMES = ["LR", "GT", "HR_A", "HR_B", "HR_C", "HR_D"]


def get(path, digest, url):
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    resp = requests.get(url, timeout=40)
    resp.raise_for_status()
    assert hashlib.sha256(resp.content).hexdigest() == digest
    path.write_bytes(resp.content)


def image_file(digest):
    return ROOT / "images" / (digest + ".png")


def metadata():
    file = ROOT / "refs/paths.json"
    if file.exists():
        meta = json.loads(file.read_text())
    else:
        paths = [
            f"train_images/{i:04}/{k}.png" for i in range(1, 4500) for k in ("GT", "LR")
        ]
        paths.extend(
            f"test_{dom}_domain_images/{i:04}/{k}.png"
            for dom in ["in", "out"]
            for i in range(1, 201)
            for k in NAMES
        )
        meta = {}
        for i in range(0, len(paths), 350):
            resp = requests.post(
                f"{HF}/api/datasets/{REPO}/paths-info/{REV}",
                json={"paths": paths[i : i + 350]},
                timeout=40,
            )
            resp.raise_for_status()
            meta.update(
                {
                    r["path"]: [r.get("lfs", {}).get("oid", r["oid"]), r["size"]]
                    for r in resp.json()
                }
            )
        assert len(meta) == len(paths)
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(json.dumps(meta))
    for k in ("GT", "LR"):
        groups = [
            {
                v[0]
                for p, v in meta.items()
                if p.startswith(s + "_images/") and p.endswith("/" + k + ".png")
            }
            for s in ("train", "test_in_domain", "test_out_domain")
        ]
        train, inside, out = groups
        assert (
            len(train) == 4499 and len(out) == 200 and inside == out and not train & out
        )
    return meta


def prepare(meta):
    for path, digest in WEIGHTS.items():
        get(ROOT / "milo" / path, digest, MILO + path)
    blobs = {v[0]: v[1] for k, v in meta.items() if k.startswith("test_out")}
    assert len(blobs) == 1149
    missing = [
        {"oid": sha, "size": n}
        for sha, n in blobs.items()
        if not image_file(sha).exists()
        or hashlib.sha256(image_file(sha).read_bytes()).hexdigest() != sha
    ]
    headers = {
        "Accept": "application/vnd.git-lfs+json",
        "Content-Type": "application/vnd.git-lfs+json",
    }

    def fetch(obj):
        sha = obj["oid"]
        get(image_file(sha), sha, obj["actions"]["download"]["href"])

    with ThreadPoolExecutor(8) as pool:
        for j in range(0, len(missing), 100):
            payload = {
                "operation": "download",
                "transfers": ["basic"],
                "objects": missing[j : j + 100],
            }
            r = requests.post(
                f"{HF}/datasets/{REPO}.git/info/lfs/objects/batch",
                json=payload,
                headers=headers,
                timeout=40,
            )
            r.raise_for_status()
            list(pool.map(fetch, r.json()["objects"]))


def group(blobs, dev):
    imgs = []
    for sha, _ in blobs:
        with Image.open(image_file(sha)) as im:
            imgs.append(np.array(im.convert("RGB")))
    return (
        torch.from_numpy(np.stack(imgs))
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(dev)
        .float()
        / 255
    )


def run():
    meta = metadata()
    prepare(meta)
    sys.path.insert(0, str(ROOT / "milo"))
    from MILO_runner import MILO

    os.chdir(ROOT / "milo")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(3)
    metric = MILO().to(dev).eval()
    rows = []
    with torch.inference_mode():
        for i in range(1, 201):
            blobs = [meta[f"test_out_domain_images/{i:04}/{k}.png"] for k in NAMES]
            images = group(blobs, dev)
            hr = images[2:]
            features = {}
            for label, im in zip(["lr", "gt"], images[:2]):
                ref = im.expand_as(hr)
                mask = metric.mask_generator(ref, hr)
                features["milo_" + label] = -(mask * abs(hr - ref)).mean((1, 2, 3))
                features["mse_" + label] = -(hr - ref).square().mean((1, 2, 3))
            features["texture"] = (
                (hr[:, :, 1:, :] - hr[:, :, :-1, :]).abs().mean((1, 2, 3))
            )
            stats = torch.stack(list(features.values()), dim=1).cpu().numpy()
            for j, slot in enumerate("ABCD"):
                sha, size = blobs[j + 2]
                rows.append(
                    dict(
                        group=i,
                        slot=slot,
                        source_hash=blobs[0][0],
                        bytes=size,
                        pristine=int(sha == blobs[1][0]),
                        **dict(zip(features, stats[j])),
                    )
                )
    text = io.StringIO()
    w = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p = ROOT / "automatic.csv.gz"
    p.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))
    print(dev, "wrote", p)


if __name__ == "__main__":
    run()
