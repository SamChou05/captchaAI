"""Retain the full event span at a fixed low resolution for the local Qwen model."""

import json
from pathlib import Path

import av
import numpy as np

Path("small").mkdir(exist_ok=True)
for case in json.loads(Path("outcome.json").read_text()):
    for uid in case["ids"]:
        path = Path("small") / f"{uid}.mp4"
        data = np.load(f"frames/{uid}.npy")
        with av.open(str(path), "w") as writer:
            stream = writer.add_stream("libx264", rate=4)
            stream.width, stream.height = 224, 126
            stream.pix_fmt = "yuv420p"
            stream.thread_count = 1
            stream.options = {"crf": "14", "preset": "ultrafast"}
            for frame in data:
                pic = av.VideoFrame.from_ndarray(frame, format="rgb24")
                for packet in stream.encode(pic):
                    writer.mux(packet)
            for packet in stream.encode():
                writer.mux(packet)
