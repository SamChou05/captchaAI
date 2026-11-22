"""Run the public Northwestern human-trained prominence estimator."""

import itertools
import json
from pathlib import Path

import emphases
import numpy as np
import pypar
import torch
from common import audio, clips

torch.set_num_threads(2)
checkpoint = Path("emphases-main/emphases/assets/checkpoints/checkpoint.pt")
align = {
    x["clip"]: x["spans"]
    for x in map(json.loads, Path("emphaclass.jsonl").read_text().splitlines())
}
with torch.inference_mode(), Path("nwu.jsonl").open("w") as out:
    for i, (key, txt) in enumerate(clips()):
        waveform, seconds = audio(key)
        spans = align[key]
        mids = [(a[1] + b[0]) * 0.01 for a, b in itertools.pairwise(spans)]
        edges = [0.0, *mids, len(waveform) / 16000]
        words = txt.split()
        items = [
            pypar.Word(w, [pypar.Phoneme("t", a, b)])
            for w, a, b in zip(words, edges, edges[1:])
        ]
        alignment = pypar.Alignment(items)
        result = (
            emphases.from_alignment_and_audio(
                alignment, torch.from_numpy(waveform)[None], 16000, checkpoint
            )
            .ravel()
            .tolist()
        )
        assert len(result) == 6 and np.isfinite(result).all()
        out.write(json.dumps({"clip": key, "values": result}) + "\n")
        if i % 100 == 0:
            print(i, flush=True)
