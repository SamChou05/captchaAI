"""Score video clips with NVIDIA PPE and the pinned V-JEPA 2.1 EMA encoder."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from checks.physical_plausibility.attention import load_bundle, threshold_logit
from checks.physical_plausibility.features import (
    IMAGE_MEAN,
    IMAGE_STD,
    letterbox_frames,
)
from checks.physical_plausibility.model import (
    _clean_encoder_state_dict,
    duration_spanning_indices,
)

VJ = "vjepa2-204698b45b3712590f06245fbfba32d3be539812"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode(path, n=64):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    info = json.loads(subprocess.check_output(cmd))["streams"][0]
    width, height = (int(info[k]) for k in ["width", "height"])
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-filter_threads",
        "1",
        "-vf",
        "format=yuv420p",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    bgr = np.frombuffer(subprocess.check_output(args), np.uint8).reshape(
        -1, height, width, 3
    )
    total = len(bgr)
    if "nb_frames" in info:
        assert int(info["nb_frames"]) == total
    indices = duration_spanning_indices(total, n)
    return np.ascontiguousarray(bgr[indices, :, :, ::-1]), total


def inputs(path, n=64):
    frames, total = decode(path, n)
    canvas, weight = letterbox_frames(frames)
    v = (np.clip(canvas, 0, 1) - IMAGE_MEAN) / IMAGE_STD
    assert v.shape == (n, 384, 384, 3)
    x = np.ascontiguousarray(v.transpose(3, 0, 1, 2)[None])
    return x, weight, total


def build(device):
    source = torch.load("backbone.pt", weights_only=True, mmap=True, map_location="cpu")
    state = _clean_encoder_state_dict(source["ema_encoder"])
    if device == "mlx":
        import mlx.core as mx
        from vjepa2_core_mlx.utils.weights import load_torch_state_dict

        net = load_torch_state_dict(None, state, strict=True)
        net.set_dtype(mx.bfloat16)
        net.eval()
        mx.eval(net.parameters())
        return net
    model = torch.hub.load(
        VJ, "vjepa2_1_vit_large_384", source="local", pretrained=False
    )[0]
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def embed(net, x, device):
    if device == "mlx":
        import mlx.core as mx

        v = net(mx.array(x).astype(mx.bfloat16), training=False)
        return torch.from_numpy(np.array(v.astype(mx.float16)))
    with torch.autocast(
        device_type=device, dtype=torch.bfloat16, enabled=device != "cpu"
    ):
        v = net(torch.from_numpy(x).to(device), training=False)
    return v.half().cpu()


def head_score(head, tokens, weight):
    assert tokens.shape[-1] == 1024
    nt = tokens.shape[1] // 576
    w = torch.from_numpy(np.tile(weight.reshape(-1), nt))
    keep = w > 0
    values = tokens[:, keep]
    assert torch.isfinite(values).all()
    return float(head(values, w[None, keep]).item())


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--device", choices=["mlx", "cpu", "cuda", "mps"], default="mlx")
    p.add_argument("--out", type=Path, default=Path("predictions.jsonl"))
    p.add_argument("--limit", type=int)
    p.add_argument("--frames", type=int, choices=[16, 32, 64], default=64)
    return p.parse_args()


def prefetch(pending, n):
    with ThreadPoolExecutor(max_workers=1) as pool:
        it = iter(pending)

        def load(item):
            row, path, sha = item
            return row, sha, *inputs(path, n)

        job = pool.submit(load, next(it)) if pending else None
        while job:
            current = job.result()
            item = next(it, None)
            job = pool.submit(load, item) if item else None
            yield current


def main():
    args = parse()
    torch.set_num_threads(2)
    head, bundle = load_bundle("model.pt")
    known = set(bundle["training_and_selection_video_sha256"])
    threshold = threshold_logit(bundle)
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines()][: args.limit]
    assert len({r["id"] for r in rows}) == len(rows)
    start = time.monotonic()
    net = build(args.device)
    print("loaded", time.monotonic() - start, flush=True)
    done = (
        {r["id"]: r for r in map(json.loads, args.out.read_text().splitlines())}
        if args.out.exists()
        else {}
    )
    pending = []
    for row in rows:
        path = args.manifest.parent / row["path"]
        if not path.is_file():
            print("pending", row["id"], flush=True)
            continue
        sha = digest(path)
        assert sha == row["sha256"]
        if row["id"] in done:
            assert done[row["id"]]["sha256"] == sha
            assert done[row["id"]].get("sampled_frames", 64) == args.frames
            continue
        pending.append((row, path, sha))
    t = time.monotonic()
    with args.out.open("a") as f:
        for row, sha, x, w, total in prefetch(pending, args.frames):
            t1 = time.monotonic()
            features = embed(net, x, args.device)
            assert features.shape == (1, args.frames // 2 * 576, 1024)
            bad = head_score(head, features, w)
            prob = float(torch.sigmoid(torch.tensor(-bad, dtype=torch.float64)))
            data = {
                "id": row["id"],
                "sha256": sha,
                "frames": total,
                "sampled_frames": args.frames,
                "bad_logit": bad,
                "plausibility_score": prob,
                "accepted": bad < threshold,
                "training_overlap": sha in known,
            }
            print(json.dumps(data, allow_nan=False), file=f, flush=True)
            print(
                row["id"], round(t1 - t, 2), round(time.monotonic() - t1, 2), flush=True
            )
            t = time.monotonic()


if __name__ == "__main__":
    main()
