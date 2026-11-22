"""Within-word pitch cues on the clips aligned by score_empha.py."""

import json
from pathlib import Path

import numpy as np
import parselmouth
from common import audio

with Path("prosody.jsonl").open("w") as out:
    for r in map(json.loads, Path("emphaclass.jsonl").read_text().splitlines()):
        x, _ = audio(r["clip"])
        pitch = parselmouth.Sound(x.astype(float), sampling_frequency=16000).to_pitch(
            time_step=0.01, pitch_floor=60, pitch_ceiling=550
        )
        hz = pitch.selected_array["frequency"]
        times = pitch.xs()
        valid = hz > 0
        center = np.median(hz[valid]) if valid.any() else 150
        p = []
        for a, b in r["spans"]:
            f = hz[valid & (times >= a * 0.02) & (times < b * 0.02)]
            if len(f):
                low, mid, high = np.quantile(np.log(f / center), [0.1, 0.5, 0.9])
                p.append([mid, high - low])
            else:
                p.append([0, 0])
        out.write(json.dumps({"clip": r["clip"], "values": p}) + "\n")
