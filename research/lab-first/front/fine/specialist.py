"""Run the pinned Orient Anything V2 classifier, one view per sequence.

The output is azimuth logits. Source metadata are used only to schedule images.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from predict import initialize, load_and_preprocess_images


@torch.inference_mode()
def run(weights):
    torch.set_num_threads(4)
    model, dtype = initialize(Path(weights), "mps")
    phases = json.loads(Path("angles.json").read_text())
    output = Path("logits")
    output.mkdir(exist_ok=True)
    start = time.monotonic()
    jobs = ["pairs", "context"]
    if "--natural" in sys.argv:
        proposals = {r["id"]: r for r in json.loads(Path("proposals.json").read_text())}
        assert set(proposals) == set(phases)
        jobs = ["natural", "opposite"]
    for job in jobs:
        for index, (code, phase) in enumerate(phases.items()):
            nearest = int(np.round(-phase / 10)) % 36
            primary = {(nearest + offset) % 36 for offset in [-9, -3, -1, 0, 1, 3, 9]}
            context = {0, 9, 18, 27} - primary
            indices = sorted(primary if job == "pairs" else context)
            if job == "natural":
                r = proposals[code]
                indices = sorted({r["semantic"], r["geometric"]} - primary - context)
                if not indices or r["semantic"] == r["geometric"]:
                    continue
            if job == "opposite":
                r = proposals[code]
                s, g = r["semantic"], r["geometric"]
                already_scored = {s, g} if s != g else set()
                indices = sorted(
                    {s, g, (g + 18) % 36} - primary - context - already_scored
                )
                if not indices:
                    continue
            paths = [Path("ring", code, f"{k}.png") for k in indices]
            checksums = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
            dest = output / f"{code}-{job}.npz"
            if dest.exists():
                with np.load(dest) as data:
                    assert data["checksums"].tolist() == checksums
                    assert data["indices"].tolist() == indices
                continue
            tensors = load_and_preprocess_images(paths, mode="pad")
            values = []
            for chunk in tensors.split(2):
                images = chunk[:, None].to(device="mps", dtype=dtype)
                values.append(model(images)[:, :360].float().cpu().numpy())
            logits = np.concatenate(values).astype(np.float16)
            assert np.isfinite(logits).all()
            np.savez_compressed(
                dest, indices=indices, checksums=checksums, logits=logits
            )
            if index % 5 == 0:
                print(job, code, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
