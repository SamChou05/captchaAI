"""Summarize a frozen wildlife detector on five views of each photographed bird."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from birds import photos, views

sys.path.insert(0, str(Path.cwd()))
from biref.birefnet import BiRefNet


def summarize(logits, box):
    h, w = logits.shape
    x0, y0, x1, y1 = np.rint(np.array(box) * [w, h, w, h]).astype(int)
    true = np.zeros((h, w), bool)
    true[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = True
    assert true.any()
    p = 1 / (1 + np.exp(-logits.clip(-60, 60)))
    inside = logits[true]
    outside = logits[~true]
    return {
        "inside_peak": float(inside.max()),
        "margin": float(inside.max() - outside.max()),
        "box_mass": float(p[true].sum() / max(1e-20, p.sum())),
        "mean_in": float(p[true].mean()),
        "peak_hit": int(inside.max() > outside.max()),
    }


@torch.inference_mode()
def main(device, size):
    torch.set_num_threads(2)
    net = BiRefNet()
    net.load_state_dict(load_file("biref/model.safetensors"))
    net = net.eval().to(device)
    dst = Path(f"biref{size}.jsonl")
    done = (
        {json.loads(s)["id"] for s in dst.read_text().splitlines()}
        if dst.exists()
        else set()
    )
    with dst.open("a") as f:
        for uid, pic in photos().items():
            if uid in done:
                continue
            metrics = []
            for im, box in views(*pic):
                resized = im.resize((size, size), Image.Resampling.BILINEAR)
                a = np.asarray(resized, dtype="float32") / 255
                a -= np.float32([0.485, 0.456, 0.406])
                a /= np.float32([0.229, 0.224, 0.225])
                inp = torch.from_numpy(a.transpose(2, 0, 1).copy())[None].to(device)
                logits = net(inp)[-1][0, 0].cpu().numpy()
                metrics.append(summarize(logits, box))
            print(
                json.dumps({"id": uid, "metrics": metrics}, allow_nan=False),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
