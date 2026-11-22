"""Score the public views only. Files outside the manifest are never examined."""

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from vggt.utils.load_fn import load_and_preprocess_images
from vision_tower import VGGT_OriAny_Ref

CHECKSUM = "7b6b7f258d32b95123b9d023005ecca357d8ab944fb83476f532d3cf7a2295eb"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def initialize(weights, device):
    assert digest(weights) == CHECKSUM
    state = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = VGGT_OriAny_Ref(dtype=dtype, out_dim=900, nopretrain=True)
    model.load_state_dict(state, strict=True, assign=True)
    for k in ("camera_head", "depth_head", "point_head", "track_head"):
        delattr(model.vggt, k)
    del model.tgt_sampler
    model.to(device=device, dtype=dtype)
    return model.eval(), dtype


def summarize(logits):
    assert np.isfinite(logits).all() and logits.shape[1] == 900
    scores = expit(logits[:, :360].astype(float))
    distribution = scores / scores.sum(1, keepdims=True)
    angle = np.arange(360)
    # Four 90-degree sectors centered at 0,90,180,270. Boundary mass split evenly.
    dist = np.abs((angle[:, None] - np.arange(4)[None, :] * 90 + 180) % 360 - 180)
    quadrant = distribution @ ((dist < 45) + 0.5 * (dist == 45))
    q = quadrant[:, 0]
    assert np.allclose(quadrant.sum(1), 1)
    result = dict(
        choice=int(q.argmax()),
        front_scores=q.tolist(),
        quadrants=quadrant.tolist(),
        azimuth_deg=logits[:, :360].argmax(1).tolist(),
        elevation_deg=(logits[:, 360:540].argmax(1) - 90).tolist(),
        roll_deg=(logits[:, 540:].argmax(1) - 180).tolist(),
        strength=np.abs(distribution @ np.exp(1j * angle * np.pi / 180)).tolist(),
    )
    if len(q) == 4:
        # No assumption about permutation. Marginalize all 24 assignments of
        # four distinct directions with equal priors.
        perm = np.array(list(itertools.permutations(range(4))))
        likelihood = quadrant[np.arange(4), perm].prod(1)
        prob = (likelihood[:, None] * (perm == 0)).sum(0) / likelihood.sum()
        result.update(constrained_choice=int(prob.argmax()), constrained_scores=prob.tolist())
    return result


@torch.inference_mode()
def main(args):
    root = Path(args.manifest).parent
    data = json.loads(Path(args.manifest).read_text())
    records = [(r["id"], [root / p for p in r["views"]]) for r in data]
    assert len(set(r[0] for r in records)) == len(records)
    out = Path(args.out)
    saved = {r["id"]: r for r in map(json.loads, out.open())} if out.exists() else {}
    torch.set_num_threads(4)
    t = time.monotonic()
    model, dtype = initialize(Path(args.weights), args.device)
    print("model loaded", time.monotonic() - t, flush=True)
    with out.open("a") as f:
        for i, (uid, views) in enumerate(records):
            checksum = [digest(p) for p in views]
            if uid in saved:
                assert saved[uid]["sha256"] == checksum
                continue
            tensors = load_and_preprocess_images(views, mode="pad")
            prediction = []
            for chunk in tensors.split(args.batch):
                imgs = chunk[:, None].to(args.device, dtype=dtype)
                prediction.append(model(imgs).float().cpu().numpy())
            result = summarize(np.concatenate(prediction))
            f.write(json.dumps(dict(id=uid, sha256=checksum, **result), allow_nan=False) + "\n")
            f.flush()
            if i % 5 == 0:
                print(i, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--weights", default=".work/weights.pt")
    parser.add_argument("--out", default="predictions.jsonl")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch", type=int, default=2)
    main(parser.parse_args())
