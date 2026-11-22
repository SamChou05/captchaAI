"""Score playback speed with official VideoDataset and three-pass inference."""

import argparse
import hashlib
import json
import math
import sys
import time
import types
from pathlib import Path

import torch

from estimate import MODEL, approximate, attention

sys.path.insert(0, str(MODEL))

from dataset import SlidingWindowDataset, VideoDataset
from safetensors.torch import load_file
from transformers import VideoMAEImageProcessor
from utils import prepare_model_config
from videomaev2 import VideoMAEv2Config, VideoMAEv2ForVideoClassification


def run_one(model, raw, config, device, batch_size=2):
    fps = raw["fps"]
    duration = config["clip_duration"]
    length = raw["pixel_values"].shape[1] / fps
    frame_ids = torch.arange(raw["pixel_values"].shape[1])[None, :, None, None]
    dtype = next(model.parameters()).dtype
    multiplier = 1.0
    trace = []
    memo = {}
    for _ in range(3):
        batch = SlidingWindowDataset(
            frame_ids, fps, duration * multiplier, config["num_frames_to_sample"]
        )
        arr = [tuple(batch[j]["video"].ravel().tolist()) for j in range(len(batch))]
        if not arr:
            raise ValueError(
                f"Input must have at least {duration:.3f} seconds of video"
            )
        new = [k for k in arr if k not in memo]
        for j in range(0, len(new), batch_size):
            idx = new[j : j + batch_size]
            pixels = torch.stack(
                [raw["pixel_values"][:, list(k)].permute(1, 0, 2, 3) for k in idx]
            )
            values = (
                model(pixel_values=pixels.to(dtype=dtype, device=device))
                .logits.flatten()
                .float()
                .tolist()
            )
            memo.update(zip(idx, values, strict=True))
        logits = [memo[k] for k in arr]
        speed = math.exp(sum(logits) / len(logits)) / multiplier
        trace.append(
            {"sampling_factor": multiplier, "log_outputs": logits, "speed": speed}
        )
        multiplier = max(
            config["sample_fps"] / fps + 1e-9, min(length / duration - 1e-9, 1 / speed)
        )
    return {
        "speed": speed,
        "log_speed": math.log(speed),
        "normal_score": -abs(math.log(speed)),
        "correction_factor": 1 / speed,
        "trace": trace,
    }


def setup(device, fast):
    cfg = VideoMAEv2Config.from_pretrained(MODEL)
    cfg.num_labels = 1
    model = VideoMAEv2ForVideoClassification(cfg)
    weights = load_file(str(MODEL / "model.safetensors"))
    weights.pop("beta")
    model.load_state_dict(weights, strict=True)
    model.eval().to(device)
    if fast:
        for blk in model.videomaev2.model.blocks:
            blk.attn.forward = types.MethodType(attention, blk.attn)
    proc = VideoMAEImageProcessor.from_pretrained(MODEL)
    return model, prepare_model_config(proc, model)


@torch.inference_mode()
def run(folder, out, device, limit, area, reference):
    torch.set_num_threads(2)
    model, config = setup(device, not reference)
    if area and not reference and device == "mps":
        model.half()
    vs = VideoDataset(folder, config)
    file = Path(out)
    done = (
        {r["id"]: r["sha256"] for r in map(json.loads, file.read_text().splitlines())}
        if file.exists()
        else {}
    )
    t = time.time()
    with file.open("a") as fp:
        for j, path in enumerate(vs.video_paths[:limit]):
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.stem in done:
                assert done[path.stem] == sha
                continue
            raw, motion = approximate(path) if area else (vs[j], {})
            pred = run_one(model, raw, config, device, 1 if reference else 2)
            result = dict(
                id=path.stem,
                sha256=sha,
                frames=raw["pixel_values"].shape[1],
                fps=raw["fps"],
                **motion,
                **pred,
            )
            print(json.dumps(result), file=fp, flush=True)
            print(
                j + 1, path.name, pred["speed"], round(time.time() - t, 1), flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("out")
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--limit", type=int)
    p.add_argument("--area", action="store_true")
    p.add_argument("--reference", action="store_true")
    run(**vars(p.parse_args()))
