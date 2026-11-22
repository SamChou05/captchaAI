"""Pool five uniformly spaced DINOv2 ViT-B/14 frame features per video."""

import json
import sys
from pathlib import Path

import av
import numpy as np
import torch
from dinov2.models.vision_transformer import vit_base
from PIL import Image


def pixels(uid):
    with av.open(f"small/{uid}.mp4") as reader:
        reader.streams.video[0].thread_count = 1
        imgs = [
            np.asarray(f.to_image().resize((168, 168), Image.Resampling.BICUBIC))
            for i, f in enumerate(reader.decode(video=0))
            if i % 4 == 0
        ]
    assert len(imgs) == 5
    return np.stack(imgs)


@torch.inference_mode()
def run(weights):
    torch.set_num_threads(2)
    net = vit_base(patch_size=14, img_size=518, block_chunks=0, init_values=1.0)
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    net.eval()
    ids = [
        json.loads(x)["id"]
        for x in Path("data/blind_manifest.jsonl").read_text().splitlines()
    ]
    result = []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    for j in range(0, len(ids), 4):
        batch = ids[j : j + 4]
        x = torch.from_numpy(np.concatenate([pixels(uid) for uid in batch]))
        x = x.permute(0, 3, 1, 2).float().div_(255)
        feat = net((x - mean) / sd).reshape(len(batch), 5, -1).numpy()
        result.append(np.concatenate([feat.mean(1), feat.std(1), feat.max(1)], axis=-1))
        if j % 32 == 0:
            print(j, flush=True)
    np.savez_compressed("dino.npz", id=ids, feature=np.concatenate(result))


if __name__ == "__main__":
    run(sys.argv[1])
