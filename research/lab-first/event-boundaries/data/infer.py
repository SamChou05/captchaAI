"""Run DiffGEBD on local held-out Kinetics videos."""

import hashlib
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, str(Path("DiffGEBD-main").resolve()))
from modeling import build_model, cfg


def load_model(device):
    cfg.set_new_allowed(True)
    cfg.merge_from_file("config.yaml")
    cfg.DIFFUSION.SAMPLING_TIMESTEPS = 32
    cfg.DIFFUSION.CFG_SCALE = 7.0
    model = build_model(cfg)
    state = torch.load("model.pth", weights_only=True, map_location="cpu", mmap=True)
    assert state["epoch"] == 14
    model.load_state_dict(state["model"])
    model.device = device
    return model.eval().to(device)


TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def frames(row):
    path = Path("videos") / (row["id"] + ".mp4")
    wanted = np.linspace(1, row["num_frames"], 100, dtype=int) - 1
    indices = set(wanted)
    with av.open(path) as video:
        s = video.streams.video[0]
        assert (
            s.frames == row["num_frames"]
            and abs(float(s.average_rate) - row["fps"]) < 0.01
        )
        s.thread_count = 1
        out = {}
        pts = []
        for i, v in enumerate(video.decode(s)):
            pts.append(v.time)
            if i in indices:
                out[i] = TRANSFORM(v.to_image())
    assert (
        len(pts) == row["num_frames"]
        and np.max(np.abs(np.array(pts) - pts[0] - np.arange(len(pts)) / row["fps"]))
        < 0.06
    )
    return wanted / row["fps"], torch.stack([out[i] for i in wanted])


@torch.inference_mode()
def main(device="cpu", limit=10000):
    torch.set_num_threads(3)
    model = load_model(device)
    path = Path("diffgebd.jsonl")
    done = (
        {json.loads(s)["id"] for s in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    dest = Path("embeddings")
    dest.mkdir(exist_ok=True)
    items = json.loads(Path("available.json").read_text())
    with path.open("a") as f, Path("clips.jsonl").open() as source:
        for r in map(json.loads, source):
            uid = r["id"]
            if uid not in items or uid in done:
                continue
            start = time.perf_counter()
            times, batch = frames(r)
            seed = int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "little")
            torch.manual_seed(seed)
            feat = model.backbone_forward(batch[None].to(device))
            cond = model.encoder(feat).permute(2, 0, 1)
            assert cond.shape == (100, 1, 512)
            scores = model.ddim_sample(cond.repeat(1, 5, 1), 32).cpu().numpy()
            assert scores.shape == (5, 100) and np.isfinite(scores).all()
            np.save(dest / (uid + ".npy"), cond[:, 0].cpu().numpy().astype("float16"))
            print(
                json.dumps(
                    {
                        "id": uid,
                        "times": times.tolist(),
                        "scores": scores.mean(axis=0).tolist(),
                        "draws": scores.tolist(),
                    }
                ),
                file=f,
                flush=True,
            )
            print(uid, round(time.perf_counter() - start, 2), flush=True)
            limit -= 1
            if not limit:
                break


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10000)
