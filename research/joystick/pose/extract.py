"""Extract DA3 camera poses for the full clips and independent short windows."""

import argparse
import json
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, groupby
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "readers"), str(ROOT)]
from build import FRAMES
from design import CODES, SIDES, eligible, subsequent_starts, table
from flow.extract import command
from score import ARCHIVE
from source.prepare import fetch

REV = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
CODE_SHA = "a19b31f64ed11d5c38438ea0f3e0864eecc299044967026749304c3a03dcf053"
MODELS = {
    "small": (
        "DA3-SMALL",
        "e08cab65ca0ec38e7826075418411ab90cab4da3",
        "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf",
    ),
    "large": (
        "DA3-LARGE-1.1",
        "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c",
        "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64",
    ),
}
FULL = (0, *range(7, 184, 8))


def camera(work, code, model, device):
    fetch(
        work,
        REV,
        CODE_SHA,
        base="https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/zip",
    )
    archive = work / REV
    prefix = f"Depth-Anything-3-{REV}/src"
    with zipfile.ZipFile(archive) as z:
        z.extractall(code, [f for f in z.namelist() if f.startswith(prefix + "/")])
    src = Path(code) / prefix
    sys.path.insert(0, str(src))
    from depth_anything_3.model.cam_dec import CameraDec
    from depth_anything_3.model.dinov2.dinov2 import DinoV2

    name, rev, sha = MODELS[model]
    fetch(
        work / name,
        "model.safetensors",
        sha,
        base=f"https://huggingface.co/depth-anything/{name}/resolve/{rev}",
    )
    state = load_file(work / name / "model.safetensors")
    cfg = yaml.safe_load(
        (src / "depth_anything_3" / "configs" / f"da3-{model}.yaml").read_text()
    )
    del cfg["net"]["__object__"]
    encoder = DinoV2(**cfg["net"])
    head = CameraDec(cfg["cam_dec"]["dim_in"])
    for module, start in [(encoder, "model.backbone."), (head, "model.cam_dec.")]:
        module.load_state_dict(
            {k[len(start) :]: v for k, v in state.items() if k.startswith(start)}
        )
        module.eval().to(device)
    dtype = torch.float32 if model == "small" else torch.bfloat16
    encoder.to(dtype)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    @torch.inference_mode()
    def infer(batch):
        x = torch.from_numpy(batch).permute(0, 1, 4, 2, 3).float() / 255
        x = ((x - mean) / std).contiguous().to(device).to(dtype)
        features, _ = encoder(x, ref_view_strategy="first")
        poses = head(features[-1][1].float()).cpu().numpy()
        assert np.isfinite(poses).all()
        return poses

    return infer


def decode(path, frames):
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    selected = set(frames)
    images = []
    try:
        for i in range(max(frames) + 1):
            if not video.grab():
                raise ValueError(f"Missing frame {i} in {path}")
            if i in selected:
                ok, frame = video.retrieve()
                if not ok:
                    raise ValueError(f"Bad frame {i} in {path}")
                images.append(
                    cv2.resize(frame, (224, 140), interpolation=cv2.INTER_AREA)[
                        :, :, ::-1
                    ]
                )
    finally:
        video.release()
    return np.stack(images)


def initial(infer, clips, pool):
    frames = sorted(set(FRAMES) | set(FULL))
    prefix_ix = [frames.index(k) for k in FRAMES]
    full_ix = [frames.index(k) for k in FULL]
    prefix = []
    full = []
    for chunk in batched(clips, 8):
        jobs = [pool.submit(decode, path, frames) for path in chunk]
        for pair in batched(jobs, 2):
            batch = np.stack([j.result() for j in pair])
            prefix.extend(infer(batch[:, prefix_ix]))
            full.extend(infer(batch[:, full_ix]))
    return {"full": np.array(full), "prefix": np.array(prefix)}


def later(infer, source, manifest, pool):
    reader_rows = [json.loads(l) for l in ARCHIVE.read_text().splitlines()]
    groups = table(source, "scene_groups")
    held = {groups[r["pair_id"]]["group_id"] for r in reader_rows}
    panel = sorted(
        (r["pair_id"], r["side"], r["start"]) for r in reader_rows if r["start"]
    )
    other = []
    for pid, row in manifest.items():
        if groups[pid]["group_id"] not in held and eligible(row):
            runs = sum(
                k in CODES and len(list(v)) >= 4 for k, v in groupby(row["actions"])
            )
            if runs >= 3:
                start = subsequent_starts(row)[1]
                other.extend((pid, s, start) for s in SIDES)

    def window(item):
        pid, s, t = item
        return decode(source / manifest[pid][s], [t + i for i in FRAMES])

    features = []
    # Match source precision: panel poses were serialized as JSON doubles
    # before differencing. The later extension used float32 directly.
    for items, batch_size, dtype in [(panel, 2, np.float64), (other, 8, np.float32)]:
        for batch in batched(items, batch_size):
            poses = infer(np.stack(list(pool.map(window, batch))))
            features.extend(
                prefix_features(step(pose.astype(dtype), FRAMES)) for pose in poses
            )
    return {"windows": np.array(panel + other), "later": np.array(features)}


def step(a, frm):
    rot = Rotation.from_quat(a[:, 3:7])
    t = rot[:-1].inv().apply(np.diff(a[:, :3], axis=0))
    r = (rot[:-1].inv() * rot[1:]).as_matrix()
    yaw = np.arctan2(-r[:, 2, 0], np.hypot(r[:, 0, 0], r[:, 1, 0]))
    pitch = np.arctan2(r[:, 2, 1], r[:, 2, 2])
    roll = np.arctan2(r[:, 1, 0], r[:, 0, 0])
    return (
        np.concatenate([t, np.rad2deg(np.column_stack([yaw, pitch, roll]))], axis=1)
        / np.diff(frm)[:, None]
    )


def quantize(v, threshold):
    norm = np.linalg.norm(v[:, :3], axis=-1, keepdims=True)
    t = v[:, [0, 2]]
    r = v[:, 3:5]
    return np.column_stack(
        [
            np.sign(t) * (abs(t) > 0.5 * norm) * (norm > threshold),
            np.sign(r) * (abs(r) > 0.2),
        ]
    )


def official(v, action):
    return max(
        np.mean(np.all(quantize(v, q) == action, axis=-1)) for q in (0.002, 0.005, 0.01)
    )


def slot_features(v):
    x = v * np.array([100, 100, 100, 1, 1, 1])
    magnitude = np.linalg.norm(x, axis=-1)
    relative = x / (1e-4 + np.median(magnitude))
    pad = np.pad(x, ((1, 1), (0, 0)), mode="edge")
    smooth = (pad[:-2] + 2 * x + pad[2:]) / 4
    return np.column_stack([x, relative, smooth, pad[:-2], pad[2:]])


def prefix_features(v):
    return np.concatenate([v.mean(0), np.median(v, axis=0), v.std(0), v[0], v[-1]])


def make_features(manifest, keys, poses):
    ids, sides = np.asarray(keys).T
    full = np.stack([step(v.astype(float), FULL) for v in poses["full"]])
    prefix = np.stack(
        [prefix_features(step(v.astype(float), FRAMES)) for v in poses["prefix"]]
    )
    target = {
        pid: np.array([command(token) for token in row["actions"]])
        for pid, row in manifest.items()
    }
    # The requested commands enter only the separate geometry score.
    return {
        "pair_id": ids,
        "side": sides,
        "full": np.stack([slot_features(v) for v in full]),
        "prefix": prefix,
        "geometry": np.array(
            [official(v, target[pid]) for v, pid in zip(full, ids, strict=True)]
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("model", choices=list(MODELS))
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    manifest = table(args.source, "manifest")
    keys = [(pid, s) for pid in sorted(manifest) for s in SIDES]
    clips = [args.source / manifest[pid][s] for pid, s in keys]
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with (
        tempfile.TemporaryDirectory(dir=args.output) as tmp,
        ThreadPoolExecutor(4) as pool,
    ):
        net = camera(args.output, tmp, args.model, args.device)
        features = make_features(manifest, keys, initial(net, clips, pool))
        if args.model == "large":
            features.update(later(net, args.source, manifest, pool))
        out = Path(tmp) / "features.npz"
        np.savez_compressed(out, **features)
        out.replace(args.output / (args.model + "_features.npz"))


if __name__ == "__main__":
    main()
