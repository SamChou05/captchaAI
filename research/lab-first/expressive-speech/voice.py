"""Encode known synthetic waveforms with LAION VoiceCLAP and the matching expression heads."""

import json, time
import numpy as np
import torch
from pathlib import Path
from safetensors.torch import load_file
from configuration_voiceclap import VoiceCLAPSmallConfig
from vcm import VoiceCLAPSmall
from voiceclap_heads import build_head
from emonet.generalist import read_audio


def rows():
    for row in json.load(open("emonet/metadata.json")):
        yield (
            "short",
            str(row["case"]),
            Path("emonet/audio") / (row["uid"] + ".mp3"),
            [row["head"]],
        )
    for group, path, folder in [
        ("intensity", "intensity/intensity.npz", "intensity/evoc"),
        ("category", "gpt.npz", "evoc"),
    ]:
        d = np.load(path)
        for uid in d["id"]:
            yield (
                group,
                uid,
                Path(folder) / uid,
                ["Anger", "Elation", "Sadness", "Astonishment_Surprise"],
            )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cfg = VoiceCLAPSmallConfig.from_json_file("vcc.json")
    net = VoiceCLAPSmall(cfg)
    net.load_state_dict(load_file("vc.safetensors"))
    net.audio_encoder.to(device="mps", dtype=torch.float16)
    net.audio_proj.to(device="mps", dtype=torch.float16)
    net.eval()
    p = torch.load("heads.pt", map_location="cpu", weights_only=True)
    tasks = list(rows())
    keys = set(h for t in tasks for h in t[-1])
    heads = {name: build_head(p["heads"][name]).eval() for name in keys}
    dst = Path("voice")
    dst.mkdir(exist_ok=True)
    start = time.monotonic()
    for j in range(0, len(tasks), 4):
        task = tasks[j : j + 4]
        paths = [
            dst / (grp + "-" + str(i).replace("/", "^") + ".npz")
            for grp, i, _, _ in task
        ]
        if all(path.exists() for path in paths):
            continue
        waves = np.zeros((len(task), 480000), dtype=np.float32)
        for i, (_, _, file, _) in enumerate(task):
            w = read_audio(str(file))
            assert len(w) <= 480000
            waves[i, : len(w)] = w
        mel = net.compute_log_mel(torch.from_numpy(waves)).to(
            device="mps", dtype=torch.float16
        )
        emb = net.encode_audio(mel).float().cpu()
        v = (emb - p["emb_mu"]) / p["emb_sd"]
        assert torch.isfinite(v).all()
        for i, (_, _, _, ds) in enumerate(task):
            score = np.array(
                [float(heads[name](v[i : i + 1]).reshape(-1)[0]) for name in ds]
            )
            np.savez(
                paths[i], embedding=emb[i].numpy().astype(np.float16), scores=score
            )
        if j % 100 == 0:
            print(j, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
