"""Apply the study authors' frozen ranking and score CNNs."""

import json
from pathlib import Path

import numpy as np
import torch
from network import ViewModel
from PIL import Image


class Unused:
    """Inert substitute for old checkpoint training metadata."""


def load(name):
    metadata = [
        "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
        "pytorch_lightning.callbacks.early_stopping.EarlyStopping",
        "argparse.Namespace",
    ]
    with torch.serialization.safe_globals([(Unused, k) for k in metadata]):
        weights = torch.load(
            Path(__file__).parent / (name + ".ckpt"), weights_only=True, map_location="cpu"
        )["state_dict"]
    hidden = [256, 64] if name == "score" else [128, 32]
    model = ViewModel(hidden, 0.5, False, decoder="goodness" if name == "score" else "binary")
    model.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()})
    return model.eval()


def score(model, images, pairwise):
    features = model.encoder(images)
    if not pairwise:
        return model.decoder(features).sigmoid().reshape(-1, 3)
    v = features.reshape(-1, 3, 128)
    wins = v.new_zeros((len(v), 3))
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        forward = model.decoder(v[:, i], v[:, j]).sigmoid().flatten()
        reverse = model.decoder(v[:, j], v[:, i]).sigmoid().flatten()
        p = (forward + 1 - reverse) / 2
        wins[:, i] += p / 2
        wins[:, j] += (1 - p) / 2
    return wins


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    models = {name: load(name) for name in ("filtered", "unfiltered", "score")}
    rows = list(map(json.loads, Path("sample.jsonl").read_text().splitlines()))
    with Path("cnn.jsonl").open("w") as out:
        for i in range(0, len(rows), 12):
            batch = rows[i : i + 12]
            images = []
            for r in batch:
                for c in r["cameras"]:
                    with Image.open(Path("images") / f"{r['mesh']}_{c}.jpg") as im:
                        images.append(np.asarray(im.convert("RGB")))
            tensor = torch.from_numpy(np.stack(images)).float().permute(0, 3, 1, 2) / 255.0
            scores = {k: score(m, tensor, k != "score").tolist() for k, m in models.items()}
            for j, r in enumerate(batch):
                print(
                    json.dumps(
                        {
                            "key": r["key"],
                            **{k: [round(x, 7) for x in v[j]] for k, v in scores.items()},
                        }
                    ),
                    file=out,
                )


if __name__ == "__main__":
    run()
