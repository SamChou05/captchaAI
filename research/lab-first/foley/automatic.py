"""Frozen CLAP similarity, Audiobox aesthetics, and waveform features."""

import hashlib
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import CACHE, ROOT, audio, inputs, read, resample


def aesthetics():
    # Use the original architecture with the public safetensors weights.
    folder = CACHE / "aes/src"
    sys.path.insert(0, str(folder))
    from audiobox_aesthetics.model.aes import AesMultiOutput
    from safetensors.torch import load_file

    cfg = json.loads((CACHE / "aes/config.json").read_text())
    model = AesMultiOutput(**cfg)
    model.load_state_dict(load_file(str(CACHE / "aes/model.safetensors")))
    return model.eval()


def aes(model, x):
    frames = 160000
    parts = [torch.from_numpy(x[i : i + frames]) for i in range(0, len(x), frames)]
    length = torch.tensor([len(p) for p in parts])
    wavs = torch.stack([F.pad(p, (0, frames - len(p))) for p in parts])
    mask = torch.arange(frames)[None, :] < length[:, None]
    v = model({"wav": wavs[:, None, :], "mask": mask[:, None, :]})
    scores = {}
    for k, estimate in v.items():
        norm = model.target_transform[k]
        y = estimate.reshape(-1) * norm["std"] + norm["mean"]
        scores[k] = float((y * length).sum() / length.sum())
    return scores


def acoustic(s):
    e = s * s
    section = np.array_split(e, 50)
    rms = np.sqrt([np.mean(k) for k in section])
    return {
        "level": float(np.log10(1e-7 + np.sqrt(e.mean()))),
        "compression": float(np.mean(abs(s) > 0.98)),
        "dynamics": float(np.std(rms) / (np.mean(rms) + 1e-8)),
        "silence": float(np.mean(rms < 0.001)),
        "brightness": float(np.mean((s[1:] - s[:-1]) ** 2) / (np.mean(e) + 1e-8)),
    }


@torch.inference_mode()
def main(which):
    torch.set_num_threads(2)
    if which == "aes":
        model = aesthetics()
    else:
        from transformers import ClapModel, ClapProcessor

        folder = CACHE / "clap"
        model = ClapModel.from_pretrained(folder).eval()
        proc = ClapProcessor.from_pretrained(folder)
        lookup = {}
    vecs = {}
    output = ROOT / (which + ".jsonl")
    done = (
        {r["name"] for r in read(output)}
        if output.exists() and which == "aes"
        else set()
    )
    start = time.time()
    with output.open("a" if which == "aes" else "w") as out:
        for name, text in inputs():
            if name in done:
                continue
            sr, x = audio(name)
            if which == "aes":
                clip = resample(sr, x, 16000)
                scores = {**aes(model, clip), **acoustic(clip)}
            else:
                if text not in lookup:
                    txt = proc.tokenizer(text, return_tensors="pt")
                    lookup[text] = F.normalize(model.get_text_features(**txt))
                np.random.seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
                vec = proc.feature_extractor(
                    resample(sr, x, 48000), return_tensors="pt", sampling_rate=48000
                )
                sound = F.normalize(model.get_audio_features(**vec))
                scores = {"clap": float((lookup[text] * sound).sum())}
                vecs[name] = sound[0].numpy().astype(np.float16)
            assert np.isfinite(list(scores.values())).all(), name
            print(json.dumps({"name": name, **scores}), file=out, flush=True)
            done.add(name)
            if len(done) % 25 == 0:
                print(len(done), round(time.time() - start, 1), flush=True)
    if which == "clap":
        np.savez_compressed(
            ROOT / "embeddings.npz",
            names=np.array(list(vecs)),
            features=np.stack(list(vecs.values())),
        )


if __name__ == "__main__":
    main(sys.argv[1])
