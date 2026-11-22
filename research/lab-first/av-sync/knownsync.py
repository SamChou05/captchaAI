"""SyncReward on the same induced offsets as the Amazon human comparisons."""

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from fetch import records
from infer import (
    PeAudioFeatureExtractor,
    decode,
    encode_audio,
    encode_video,
    make_model,
)
from known_data import MS, eligible


def score(model, proc, path):
    video, _, length, _, segments = decode(path, False)
    start = round(48000 * (length - 4.75) / 2)
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    wave = np.frombuffer(pcm, np.float32)
    positions = np.stack([np.arange(18) * 2, 8 + np.arange(18)])
    indices = start + 6000 * positions[None, :, :] - 48 * np.asarray(MS)[:, None, None]
    starts, inverse = np.unique(indices, return_inverse=True)
    blocks = [wave[i : i + 24000] for i in starts]
    assert min(starts) >= 0 and all(len(b) == 24000 for b in blocks)
    a = torch.cat(
        [
            encode_audio(model, proc, blocks[i : i + 35])
            for i in range(0, len(blocks), 35)
        ]
    )
    v = encode_video(model, video, segments)
    aa = a[torch.tensor(inverse.reshape(-1, 18), device=a.device)]
    vv = v[torch.tensor(np.tile(positions, (len(MS), 1)), device=v.device)]
    sync = model.score_embeddings(aa, vv).cpu().numpy().reshape(-1, 2)
    cosine = (aa * vv).sum(-1).mean(-1).cpu().numpy().reshape(-1, 2)
    return {
        str(ms): [*s.tolist(), *c.tolist()]
        for ms, s, c in zip(MS, sync, cosine, strict=True)
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model = make_model()
    proc = PeAudioFeatureExtractor.from_pretrained("pe")
    path = Path("knownsync.jsonl")
    done = {r["id"] for r in records(path)} if path.exists() else set()
    with path.open("a") as out:
        for r in eligible():
            key = r["ytid"]
            if key in done:
                continue
            scores = score(model, proc, Path("known") / (key + ".mp4"))
            print(
                json.dumps({"id": key, "scores": scores}, allow_nan=False),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main()
