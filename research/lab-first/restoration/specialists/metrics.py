"""Score native 512-pixel images with frozen public IQA weights on CPU."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import timm
import torch
import torch.nn.functional as F

sys.path.insert(
    0, os.environ.get("RESTORATION_CODE", str(Path(__file__).resolve().parent.parent))
)
from rebuild import NAMES, group, metadata

WEIGHTS = Path(os.environ.get("SPECIALIST_WEIGHTS", "weights"))
MODELS = {
    "rqi_weights.pt": "c9df8f96c216d4cd6f21fc9d627b29a010ab5faabd6554aa1867ff6d0491506d",
    "musiq.pth": "e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa",
    "topiq_nr.pth": "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c",
}


def checked(name):
    path = WEIGHTS / name
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == MODELS[name]
    return path


def get_model(metric):
    if metric.startswith("rqi"):
        from rqi import RQI

        # Full checkpoint includes the backbone.
        original = timm.create_model

        def offline(name, **kwargs):
            return original(name, pretrained=False)

        with patch("timm.create_model", offline):
            model = RQI(pretrained=False).model
        model.load_state_dict(
            torch.load(checked("rqi_weights.pt"), weights_only=True, map_location="cpu")
        )
        return model.eval()
    import pyiqa

    extra = {"backbone_pretrain": False} if metric == "topiq_nr" else {}
    return pyiqa.create_metric(
        metric,
        device="cpu",
        pretrained_model_path=str(checked(metric + ".pth")),
        **extra,
    )


def crop(images, half):
    images = images * 2 - 1
    if half:
        images = F.interpolate(
            images, size=(256, 256), mode="bilinear", align_corners=False
        )
    start = (images.shape[-1] - 224) // 2
    return images[:, :, start : start + 224, start : start + 224].contiguous()


def rqi_scores(model, images, half):
    tiles = crop(images, half).split(1)
    # The 8 calls share six bitmaps. Cache the deterministic ViT features,
    # retaining the pair head and its argument order from the published model.
    encode = model.vit.forward_intermediates
    embeddings = [
        encode(x, indices=[6, 7, 8, 9], intermediates_only=True, output_fmt="NLC")
        for x in tiles
    ]

    def cached(features, **kwargs):
        return features

    with patch.object(model.vit, "forward_intermediates", cached):
        return {
            "rqi_" + name: torch.cat(
                [model(candidate, reference) for candidate in embeddings[2:]]
            )
            for name, reference in zip(["lr", "gt"], embeddings[:2])
        }


def run(metric, shard, shards):
    if not 0 <= shard < shards:
        raise ValueError("shard outside valid range")
    torch.set_num_threads(1)
    torch.manual_seed(814)
    meta = metadata()
    model = get_model(metric)
    file = Path(f"{metric}-{shard}.jsonl")
    completed = (
        {json.loads(l)["group"] for l in file.read_text().splitlines()}
        if file.exists()
        else set()
    )
    with torch.inference_mode(), file.open("a", buffering=1) as out:
        for i in range(shard + 1, 201, shards):
            if i in completed:
                continue
            blobs = [
                meta[f"test_out_domain_images/{i:04}/{name}.png"] for name in NAMES
            ]
            images = group(blobs, "cpu")
            assert images.shape == (6, 3, 512, 512)
            if metric.startswith("rqi"):
                values = rqi_scores(model, images, metric == "rqi_half")
            else:
                values = {metric: model(images[2:])}
            r = {"group": i, "source_hash": blobs[0][0]}
            r.update({k: v.reshape(4).tolist() for k, v in values.items()})
            out.write(json.dumps(r, allow_nan=False) + "\n")
            if i % 10 == 0:
                print(metric, i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "metric",
        choices=["musiq", "topiq_nr", "rqi_native", "rqi_half"],
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    run(args.metric, args.shard, args.shards)
