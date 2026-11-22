"""Measure projected geometry and DINOv3-L similarity across a turntable."""

import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import ROOT, selected

FRAMES = [0, 60, 120, 180]


def extract(path, ref=False):
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    dist = np.linalg.norm(rgb.astype(float) - np.median(border, axis=0), axis=2)
    mask = dist > 18
    if ref:
        labels = np.zeros((256, 256), dtype=np.uint8)
        cv2.setRNGSeed(1891)
        try:
            cv2.grabCut(
                rgb, labels, (2, 2, 252, 252), None, None, 4, cv2.GC_INIT_WITH_RECT
            )
            if np.sum(labels % 2) > 300:
                mask = labels % 2 == 1
        except cv2.error:
            pass
    if not np.any(mask):
        mask = np.ones_like(mask)
    y, x = np.where(mask)
    region = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    rgb = np.where(mask[:, :, None], rgb, 225).astype(np.uint8)[region]
    fg = mask[region].astype(np.uint8)
    sz = np.array(rgb.shape[:2])
    h, w = np.maximum(1, np.round(202 * sz / sz.max()).astype(int))
    starty, startx = (224 - h) // 2, (224 - w) // 2
    area = np.s_[starty : starty + h, startx : startx + w]
    p = np.full((224, 224, 3), 225, dtype=np.uint8)
    m = np.zeros((224, 224), dtype=np.uint8)
    p[area] = cv2.resize(rgb, (w, h))
    m[area] = cv2.resize(fg, (w, h))
    return p, m


def visual_metrics(r, m):
    iou = (r & m).sum() / max(1, (r | m).sum())
    contours = lambda s: s - cv2.erode(s, np.ones((3, 3), dtype=np.uint8))
    a = contours(r)
    b = contours(m)
    distance = lambda c: cv2.distanceTransform(1 - c, cv2.DIST_L2, 3)
    chamfer = -0.5 * (
        (distance(b) * a).sum() / max(1, a.sum())
        + (distance(a) * b).sum() / max(1, b.sum())
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    loose = 1 - stats[1:, cv2.CC_STAT_AREA].max() / max(1, m.sum()) if count > 1 else 0
    return [iou, chamfer, loose]


def tensor(im, mean, std):
    t = torch.from_numpy(np.array(im)).float().permute(0, 3, 1, 2) / 255
    return (t - torch.tensor(mean).reshape(1, 3, 1, 1)) / torch.tensor(std).reshape(
        1, 3, 1, 1
    )


@torch.inference_mode()
def run(checkpoint, device="cpu"):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    network = timm.create_model(
        "vit_large_patch16_dinov3_qkvb.lvd1689m", pretrained=False
    )
    network.load_state_dict(load_file(checkpoint))
    network = network.to(device).eval()
    config = timm.data.resolve_model_data_config(network)
    features = {}
    for s in selected():
        imgs = [extract(ROOT / "inputs" / (s + ".png"), ref=True)]
        imgs.extend(
            extract(ROOT / "frames" / f"{s}_{i}" / f"{j}.png")
            for i in range(4)
            for j in FRAMES
        )
        pixels, masks = zip(*imgs, strict=True)
        x = tensor(pixels, config["mean"], config["std"]).to(device)
        v = network.forward_features(x).cpu()
        norm = torch.nn.functional.normalize
        v = norm(v, dim=-1)
        cls = (v[1:, 0] * v[0, 0]).sum(axis=-1)
        patch = v[:, network.num_prefix_tokens :]
        fg = (
            torch.from_numpy(np.stack(masks))
            .float()
            .reshape(len(masks), 14, 16, 14, 16)
            .mean(axis=(2, 4))
            .reshape(len(masks), 196)
        )
        pooled = norm((patch * fg[:, :, None]).sum(1), dim=-1)
        pooled = (pooled[1:] * pooled[0]).sum(-1)
        weights = fg[1:] + fg[0]
        same = ((patch[1:] * patch[0]).sum(-1) * weights).sum(1) / weights.sum(1)
        projected = np.array([visual_metrics(masks[0], m) for m in masks[1:]])
        combo = np.column_stack([projected, cls, pooled, same]).reshape(4, 4, -1)
        features[s] = combo
        np.savez_compressed(ROOT / "structural.npz", **features)


if __name__ == "__main__":
    run(*sys.argv[1:])
