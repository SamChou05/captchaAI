"""Score a matched subset with released SyncReward stage 1 and stage 2."""

import json
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from syncreward.model import PeAVEncoder, SyncRewardModel
from transformers import PeAudioVideoConfig
from transformers.models.pe_audio.feature_extraction_pe_audio import (
    PeAudioFeatureExtractor,
)
from transformers.models.pe_audio.modeling_pe_audio import (
    PeAudioContrastiveHead,
    PeAudioEncoder,
)
from transformers.models.pe_video.modeling_pe_video import (
    PeVideoContrastiveHead,
    PeVideoEncoder,
)

from fetch import choose

DEVICE = "mps"
DTYPE = torch.float16
RATE = 48000
SPAN = 4.75


def make_model():
    cfg = PeAudioVideoConfig.from_pretrained("pe")
    a, v = cfg.audio_video_config.audio_config, cfg.audio_video_config.video_config
    enc = PeAVEncoder(
        PeAudioEncoder(a),
        PeVideoEncoder(v),
        PeAudioContrastiveHead(a.hidden_size, cfg.text_config.hidden_size),
        PeVideoContrastiveHead(v.hidden_size, cfg.text_config.hidden_size),
    )
    model = SyncRewardModel(enc)
    model.load_state_dict(load_file("model.safetensors"), strict=True, assign=True)
    model.eval().to(DEVICE)
    # Full float16 severely distorts the audio encoder. Keep it and the
    # reward head in FP32, and use half precision only for video encoding.
    enc.video_encoder.to(dtype=DTYPE)
    enc.video_head.to(dtype=DTYPE)
    return model


def decode(path, native):
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    audio = np.frombuffer(pcm, dtype=np.float32)
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        fps = float(stream.average_rate)
        count = stream.frames
        duration = min(count / fps, len(audio) / RATE)
        start = max((duration - SPAN) / 2, 0)
        if native:
            offsets = np.rint((start + np.arange(35) / 8) * fps).astype(int)
            segments = offsets[:, None] + np.arange(max(1, round(0.5 * fps)))
        else:
            times = start + (np.arange(35)[:, None] + np.arange(4)) / 8
            segments = np.rint(times * fps).astype(int)
        inds, inverse = np.unique(segments.clip(0, count - 1), return_inverse=True)
        keep = set(inds)
        data = {}
        for i, frame in enumerate(f.decode(stream)):
            if i in keep:
                data[i] = frame.reformat(
                    width=336, height=336, format="rgb24", interpolation="BILINEAR"
                ).to_ndarray()
            if i >= max(keep):
                break
        video = np.stack([data[i] for i in inds])
    offset = round(start * RATE)
    audio = np.pad(
        audio[offset : offset + round(SPAN * RATE)],
        (0, max(0, offset + round(SPAN * RATE) - len(audio))),
    )
    return video, audio, duration, fps, inverse.reshape(segments.shape)


class Precomputed(torch.nn.Module):
    def forward(self, pixel_values_videos, padding_mask=None):
        return pixel_values_videos, padding_mask


def encode_audio(model, extractor, wav):
    enc = model.encoder
    inputs = extractor(wav, sampling_rate=RATE, return_tensors="pt", padding=True)
    kwargs = {k: v.to(DEVICE) for k, v in inputs.items()}
    out = enc.audio_encoder(**kwargs)
    return F.normalize(enc.audio_head(out.last_hidden_state.mean(dim=1)), dim=-1)


def encode_video(model, video, indices):
    enc = model.encoder
    # The video tower first encodes each frame independently. Compute the
    # projected frame embeddings once and reuse them across overlapping windows.
    frames = (
        torch.from_numpy(video.transpose(0, 3, 1, 2).copy()).to(
            device=DEVICE, dtype=DTYPE
        )
        / 127.5
        - 1
    )
    embed = enc.video_encoder.embedder
    projections = torch.cat(
        [embed(frames[i : i + 8][None])[0][0] for i in range(0, len(frames), 8)]
    )
    slices = projections[torch.tensor(indices, device=DEVICE)]
    try:
        enc.video_encoder.embedder = Precomputed()
        out = enc.video_encoder(pixel_values_videos=slices)
    finally:
        enc.video_encoder.embedder = embed
    v = F.normalize(enc.video_head(out.last_hidden_state.mean(dim=1)), dim=-1)
    return v.float()


def encode(model, extractor, video, audio, indices):
    wav = [audio[i * 6000 : i * 6000 + 24000] for i in range(35)]
    return encode_audio(model, extractor, wav), encode_video(model, video, indices)


def metrics(model, a, v):
    indices = {"full": np.arange(18) * 2, "short": 8 + np.arange(18)}
    jobs = [(name, t, t) for name, t in indices.items()]
    for offset in (1, 2, 4, 8):
        left = np.arange(18) + 8 - offset // 2
        right = left + offset
        for label, i, j in [
            ("early", left, left),
            ("late", right, right),
            ("advance", right, left),
            ("delay", left, right),
        ]:
            jobs.append((f"{offset}_{label}", i, j))
    aud = a[torch.tensor(np.stack([i for _, i, _ in jobs]), device=DEVICE)]
    vis = v[torch.tensor(np.stack([j for _, _, j in jobs]), device=DEVICE)]
    scores = model.score_embeddings(aud, vis).float().cpu().tolist()
    cosine = (aud.float() * vis.float()).sum(-1).mean(-1).cpu().tolist()
    result = {}
    for (name, _, _), score, cos in zip(jobs, scores, cosine, strict=True):
        result[name] = score
        result["cos_" + name] = cos
    assert np.isfinite(list(result.values())).all()
    return result


@torch.inference_mode()
def main(n, native):
    torch.set_num_threads(2)
    model = make_model()
    extractor = PeAudioFeatureExtractor.from_pretrained("pe")
    path = Path("native.jsonl" if native else "scores.jsonl")
    done = (
        {r["id"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    with path.open("a") as out:
        for r in choose(n).values():
            key = r["id"]
            if key in done:
                continue
            clip = Path("clips") / (key + ".mp4")
            t = time.perf_counter()
            video, audio, duration, fps, indices = decode(clip, native)
            a, v = encode(model, extractor, video, audio, indices)
            scores = metrics(model, a, v)
            print(
                json.dumps(
                    {"id": key, "duration": duration, "fps": fps, **scores},
                    allow_nan=False,
                ),
                file=out,
                flush=True,
            )
            print(key, round(time.perf_counter() - t, 3), flush=True)
            done.add(key)


if __name__ == "__main__":
    main(int(sys.argv[1]), "--native" in sys.argv)
