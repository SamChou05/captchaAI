"""Synchformer at ten controlled shifts on sources in Amazon's human study."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
from omegaconf import OmegaConf
from utils.utils import instantiate_from_config

from known_data import MS, eligible

DEVICE = "mps"


def build():
    cfg = OmegaConf.load("synch.yaml")
    cfg.model.params.afeat_extractor.params.ckpt_path = None
    cfg.model.params.vfeat_extractor.params.ckpt_path = None
    model = instantiate_from_config(cfg.model)
    state = torch.load("synch.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    return model.eval().to(DEVICE).half()


def decode(path):
    base = ["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", str(path)]
    args = [
        "-vf",
        "fps=25,scale=iw*256/'min(iw,ih)':ih*256/'min(iw,ih)',crop=224:224",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    frames = np.frombuffer(subprocess.check_output(base + args), np.uint8).reshape(
        -1, 224, 224, 3
    )
    pcm = np.frombuffer(
        subprocess.check_output(
            base + ["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]
        ),
        np.float32,
    )
    return frames, pcm


def calc(model, mel, frames, wav, known):
    # 14 overlapping 640ms windows at 320ms steps, within the interior
    # of the ten-second clip. The same video is used at all ten offsets.
    t0 = 2.6 if known else max(0, (min(len(wav) / 16000, len(frames) / 25) - 4.8) / 2)
    indices = round(25 * t0) + np.arange(14)[:, None] * 8 + np.arange(16)
    stack = (
        torch.tensor(
            frames[indices].transpose(0, 1, 4, 2, 3), device=DEVICE, dtype=torch.float16
        )
        / 127.5
        - 1
    )
    vf = model.vproj(model.extract_vfeats(stack[None], for_loop=False)).flatten(1, 2)
    result = {}
    for offset in MS if known else [0]:
        loc = (
            round(16000 * t0)
            - 16 * offset
            + np.arange(14)[:, None] * 5120
            + np.arange(10240)
        )
        spec = torch.log(mel(torch.tensor(wav[loc])) + 1e-6)
        spec = (torch.nn.functional.pad(spec, (0, 66 - spec.shape[-1])) + 4.2677393) / (
            2 * 4.5689974
        )
        af = model.aproj(
            model.extract_afeats(spec[None, :, None].half().to(DEVICE), for_loop=False)
        ).flatten(1, 2)
        probs = model.transformer(vf, af).float().softmax(-1)[0].cpu().numpy()
        assert np.isfinite(probs).all()
        result[str(offset)] = probs.tolist()
    return result


@torch.inference_mode()
def main(known):
    torch.set_num_threads(2)
    model = build()
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, win_length=400, hop_length=160, n_fft=1024, n_mels=128
    )
    out = Path("temporal.jsonl" if known else "synchformer.jsonl")
    done = (
        {r["id"] for r in map(json.loads, out.read_text().splitlines())}
        if out.exists()
        else set()
    )
    with out.open("a") as file:
        files = (
            [Path("known") / (r["ytid"] + ".mp4") for r in eligible()]
            if known
            else sorted(Path("clips").glob("*.mp4"))
        )
        for path in files:
            key = path.stem
            if key in done:
                continue
            start = time.monotonic()
            frames, wav = decode(path)
            result = calc(model, mel, frames, wav, known)
            print(json.dumps({"id": key, "scores": result}), file=file, flush=True)
            print(key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main("--known" in sys.argv)
