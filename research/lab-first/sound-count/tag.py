"""Compare two requested events with EfficientAT in 2-second overlapping windows."""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly


def records(path):
    with open(path, newline="") as source:
        return list(csv.DictReader(source))


@torch.inference_mode()
def run(directory):
    base = Path.cwd()
    os.chdir(directory)
    sys.path.insert(0, str(Path.cwd()))
    from models.mn.model import get_model
    from models.preprocess import AugmentMelSTFT

    labels = [r["display_name"] for r in records("metadata/class_labels_indices.csv")]
    os.chdir(base)
    torch.set_num_threads(2)
    mel = AugmentMelSTFT().eval()
    model = get_model().eval()
    model.load_state_dict(
        torch.load("weights.pt", map_location="cpu", weights_only=True)
    )
    with open("tags.csv", "w") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["wavname", "presence", "ordered", "contrast", "separation", "minimum"]
        )
        for row in records("clips.csv"):
            rate, raw = wavfile.read("wav" + row["wavname"])
            assert rate == 16000 and raw.ndim == 1
            samples = raw.astype(np.float32)
            if raw.dtype == np.int16:
                samples /= 32768
            audio = resample_poly(samples, 2, 1)
            starts = np.linspace(0, len(audio) - 64000, 9).astype(int)
            chunks = torch.from_numpy(np.stack([audio[i : i + 64000] for i in starts]))
            logits, _ = model(mel(chunks).unsqueeze(1))
            events = [labels.index(row["early"]), labels.index(row["late"])]
            early, late = logits.numpy()[:, events].T
            pair = early[:, None] + late[None, :]
            first, second = np.triu_indices(len(chunks), k=1)
            forward = pair[first, second].max()
            reverse = pair[second, first].max()
            gap = (late.argmax() - early.argmax()) / 8
            writer.writerow(
                [
                    row["wavname"],
                    early.max() + late.max(),
                    forward,
                    forward - reverse,
                    gap,
                    min(early.max(), late.max()),
                ]
            )


if __name__ == "__main__":
    run(sys.argv[1])
