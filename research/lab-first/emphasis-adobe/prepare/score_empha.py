"""EmphaClass 20 ms frame probabilities pooled over CTC-aligned words."""

import itertools
import json
import re
from pathlib import Path

import numpy as np
import torch
from common import audio, clips
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForAudioFrameClassification,
    Wav2Vec2ForCTC,
)

root = Path("checkpoints")
device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.set_num_threads(3)
dtype = torch.float16 if device == "mps" else torch.float32
detector = (
    Wav2Vec2ForAudioFrameClassification.from_pretrained(
        root / "emphaclass", torch_dtype=dtype
    )
    .to(device)
    .eval()
)
aligner = (
    Wav2Vec2ForCTC.from_pretrained(root / "align", torch_dtype=dtype).to(device).eval()
)
processor = Wav2Vec2FeatureExtractor.from_pretrained(root / "emphaclass")
vocab = json.loads((root / "align/vocab.json").read_text())
lookup = {v: k for k, v in vocab.items()}


def decode(logs):
    return (
        "".join(lookup[i] for i, _ in itertools.groupby(np.argmax(logs, axis=1)) if i)
        .replace("|", " ")
        .strip()
    )


def viterbi(logs, txt):
    # Standard CTC path, blank states interleaved with each character.
    sentence = "|".join(re.findall("[A-Z']+", txt.upper()))
    ids = np.array([vocab[c] for c in sentence])
    seq = np.zeros(len(ids) * 2 + 1, dtype=int)
    seq[1::2] = ids
    allowed = (seq != 0) & (seq != np.roll(seq, 2))
    length, width = len(logs), len(seq)
    previous = np.full(width, -np.inf)
    previous[0] = 0
    trail = np.zeros((length, width), np.uint8)
    for t in range(length):
        next1 = np.roll(previous, 1)
        next1[0] = -np.inf
        next2 = np.roll(previous, 2)
        next2[:2] = -np.inf
        next2[~allowed] = -np.inf
        values = np.stack([previous, next1, next2])
        trail[t] = values.argmax(0)
        previous = values.max(0) + logs[t, seq]
    pos = width - 2 + previous[-2:].argmax()
    confidence = float(previous[pos] / length)
    if not np.isfinite(confidence):
        boundaries = np.linspace(0, length, 7).round().astype(int)
        return list(itertools.pairwise(boundaries)), None
    states = np.zeros(length, dtype=int)
    for t in range(length - 1, -1, -1):
        states[t] = pos
        pos -= int(trail[t, pos])
    starts = []
    ends = []
    k = 0
    for word in sentence.split("|"):
        left = np.flatnonzero(states == 2 * k + 1).min()
        right = np.flatnonzero(states == 2 * (k + len(word) - 1) + 1).max()
        starts.append(int(left))
        ends.append(int(right + 1))
        k += len(word) + 1
    assert len(starts) == 6
    return list(zip(starts, ends)), confidence


path = Path("emphaclass.jsonl")
done = (
    {r["clip"] for r in map(json.loads, path.read_text().splitlines())}
    if path.exists()
    else set()
)
# Similar-length batches to minimize padding. Length from waveform.
data = sorted(
    (duration, k, txt, wave)
    for k, txt in clips()
    if k not in done
    for wave, duration in [audio(k)]
)
with torch.inference_mode(), path.open("a") as file:
    for offset in range(0, len(data), 8):
        batch = data[offset : offset + 8]
        inp = processor(
            [p[3] for p in batch],
            sampling_rate=16000,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        lens = aligner._get_feat_extract_output_lengths(
            inp.attention_mask.sum(-1)
        ).numpy()
        inp = {k: x.to(device) for k, x in inp.items()}
        inp["input_values"] = inp["input_values"].to(dtype)
        ctc = aligner(**inp).logits.float().log_softmax(-1).cpu().numpy()
        empha = detector(**inp).logits.float().softmax(-1)[:, :, 1].cpu().numpy()
        assert empha.shape == ctc.shape[:2]
        assert np.isfinite(empha).all() and np.isfinite(ctc).all()
        for (duration, key, txt, wave), c, p, n in zip(batch, ctc, empha, lens):
            spans, confidence = viterbi(c[:n], txt)
            words = []
            for start, end in spans:
                val = p[start:end]
                sig = wave[start * 320 : end * 320]
                words.append(
                    [
                        float(val.mean()),
                        float(val.max()),
                        float(np.mean(val >= 0.5)),
                        (end - start) / n,
                        float(np.mean(sig**2)),
                    ]
                )
            file.write(
                json.dumps(
                    {
                        "clip": key,
                        "words": words,
                        "transcript": decode(c[:n]),
                        "ctc_score": confidence,
                        "spans": spans,
                    },
                    default=int,
                )
                + "\n"
            )
        file.flush()
        if offset % 80 == 0:
            print(offset, flush=True)
