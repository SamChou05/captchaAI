"""Score private local video files with the released PhyProbe head and PE-Core-G14."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "perception"), str(ROOT / "PhyProbe-main")]
from core.vision_encoder.pe import VisionTransformer  # noqa: E402
from phyprobe._preprocess import _letterbox  # noqa: E402

NAME = "PE-Core-G14-448"
WEIGHTS = ROOT / "pe" / f"{NAME}.pt"
HEAD = ROOT / "PhyProbe-main/phyprobe/weights/pecore_paper.pt"


def load(device):
    with torch.device("meta"):
        model = VisionTransformer.from_config(NAME, pretrained=False)
    model.rope.init_tensors()
    checkpoint = torch.load(WEIGHTS, weights_only=True, map_location="cpu", mmap=True)
    state = {
        k.removeprefix("visual."): v.to(torch.bfloat16)
        for k, v in checkpoint.items()
        if k.startswith("visual.")
    }
    model.load_state_dict(state, strict=True, assign=True)
    model = model.eval().to(device)
    checkpoint = torch.load(HEAD, weights_only=True, map_location="cpu")
    cfg = checkpoint["config"]
    assert cfg["pecore_proj_head_mode"] == "stats" and cfg["pecore_variant"] == NAME
    head = nn.Sequential(
        nn.Linear(3840, 256),
        nn.GELU(),
        nn.Linear(256, 128),
        nn.GELU(),
        nn.Linear(128, 1),
    )
    head.load_state_dict(
        {
            k.removeprefix("quality_head."): v
            for k, v in checkpoint["model_state_dict"].items()
        },
        strict=True,
    )
    return model, head.eval()


def decode(path, n, size):
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 1
        fps = float(stream.average_rate or 30)
        total = stream.frames
        buffered = None
        if total == 0:
            buffered = list(src.decode(stream))
            total = len(buffered)
        if total == 0:
            raise ValueError(f"No frames in {path}")
        nr = max(1, round(total / fps * 16))
        # Match original resampling before uniform selection, including rounding and padding.
        resampled = np.minimum(total - 1, np.rint((np.arange(nr) / 16.0) * fps)).astype(
            int
        )
        if nr >= n:
            indices = resampled[np.rint(np.linspace(0, nr - 1, n)).astype(int)]
        else:
            indices = np.pad(resampled, (0, n - nr), mode="edge")
        wanted = set(indices)
        objects = {}
        sequence = src.decode(stream) if buffered is None else buffered
        for ix, frame in enumerate(sequence):
            if ix in wanted:
                arr = frame.to_ndarray(format="rgb24")[None]
                objects[ix] = _letterbox(arr, size, size).squeeze(0)
            if len(objects) == len(wanted):
                break
    if set(objects) != wanted:
        raise ValueError(f"Missing frame index in {path}")
    pixels = (
        torch.stack([objects[k] for k in indices]).float().div(255).to(torch.bfloat16)
    )
    return pixels, indices


def assets(source):
    if source.is_dir():
        paths = {p.stem: p.resolve() for p in sorted(source.glob("*.mp4"))}
    else:
        paths = {
            str(k): (source.parent / val).resolve()
            for k, val in json.loads(source.read_text()).items()
        }
    assert all(k and "/" not in k and k not in (".", "..") for k in paths)
    return paths


def pending(target, path, frames, size):
    if not target.exists():
        return True
    with np.load(target) as r:
        if (
            r["size"] != size
            or len(r["indices"]) != frames
            or r["path"].item() != str(path)
        ):
            raise ValueError(f"Existing output differs in probe settings: {target}")
    return False


@torch.inference_mode()
def predict(model, head, batch, device, chunk):
    groups = []
    for x in batch.split(chunk):
        groups.append(model(x.to(device)).float().cpu())
    features = torch.cat(groups)
    z = torch.cat(
        [features.mean(0), features.std(0, unbiased=False), features.max(0).values]
    )
    raw = head(z).item()
    if not np.isfinite(raw):
        raise ValueError("Non-finite output")
    return z.numpy(), raw


def main(args):
    torch.set_num_threads(2)
    paths = assets(args.source)
    args.dest.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k, video in paths.items():
        dest = args.dest / f"{k}.npz"
        if pending(dest, video, args.frames, args.size):
            jobs.append((video, dest))
    if args.limit:
        jobs = jobs[: args.limit]
    print("jobs", len(jobs), args.frames, args.size, flush=True)
    if not jobs:
        return
    start = time.monotonic()
    model, head = load(args.device)
    print("loaded", round(time.monotonic() - start, 1), flush=True)
    # Queue one decoded video ahead. The output retains no source images.
    with ThreadPoolExecutor(max_workers=1) as pool:
        read = pool.submit(decode, jobs[0][0], args.frames, args.size)
        for j, (path, dest) in enumerate(jobs):
            pixels, indices = read.result()
            if j + 1 < len(jobs):
                read = pool.submit(decode, jobs[j + 1][0], args.frames, args.size)
            z, raw = predict(model, head, pixels, args.device, args.batch)
            tmp = dest.with_suffix(".temp.npz")
            np.savez(
                tmp,
                features=z,
                raw=raw,
                score=np.clip(raw, 0, 1),
                indices=indices,
                size=args.size,
                path=str(path),
            )
            tmp.replace(dest)
            if j < 3 or (j + 1) % 16 == 0 or j + 1 == len(jobs):
                print(
                    j + 1,
                    "/",
                    len(jobs),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--size", type=int, default=480)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="mps")
    main(parser.parse_args())
