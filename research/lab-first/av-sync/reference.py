"""Spot-check release inference with unmodified native-frame preprocessing."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import torch
from syncreward.model import prepare_inputs
from transformers import PeAudioFeatureExtractor, PeVideoVideoProcessor

import infer
from fetch import choose


class Processor:
    def __init__(self):
        self.feature_extractor = PeAudioFeatureExtractor.from_pretrained("pe")
        self.video_processor = PeVideoVideoProcessor.from_pretrained("pe")

    def __call__(self, videos, audio, sampling_rate, **kwargs):
        return {
            **self.feature_extractor(audio, sampling_rate=sampling_rate, **kwargs),
            **self.video_processor(videos, return_tensors="pt"),
        }


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    infer.DTYPE = torch.float32
    model = infer.make_model()
    args = SimpleNamespace(num_segments=18, segment_duration=0.5, segment_stride=0.25)
    processor = Processor()
    with open("reference.jsonl", "w") as out:
        for r in list(choose(1).values())[:4]:
            key = r["id"]
            path = Path("clips") / (key + ".mp4")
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
            with av.open(str(path)) as f:
                fps = float(f.streams.video[0].average_rate)
                frames = np.stack(
                    [v.to_ndarray(format="rgb24") for v in f.decode(video=0)]
                )
            batch = {
                "video": [frames],
                "audio": [np.frombuffer(pcm, np.float32)],
                "fps": [fps],
            }
            x = prepare_inputs(processor, batch, args, "center", "mps")
            score = float(model(x, encode_batch_size=1).item())
            print(json.dumps({"id": key, "reference": score}), file=out, flush=True)


if __name__ == "__main__":
    main()
