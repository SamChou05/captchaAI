"""Evaluate every frozen student on the independent EvalMuse inventory."""

import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from safetensors.torch import load_file

import encode
from adapter import Suffix, load_cache, restore
from train import infer


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "eval"
    import gzip

    with gzip.open(Path(__file__).with_name("external_cases.json.gz"), "rt") as f:
        cases = json.load(f)[name]
    rows = [{k: r[k] for k in ("id", "question", "image_path")} for r in cases]
    folder = Path(name + "cache")
    encode.encode(rows, folder, Path.cwd())
    gc.collect()
    torch.mps.empty_cache()
    ids = [r["id"] for r in rows]
    cache = load_cache(ids, folder=folder)
    model = Suffix(
        torch.load("cache/suffix.pt", map_location="cpu", weights_only=True)
    ).to("mps")
    preds = {"zero_shot": cache["logits"].float().softmax(-1).cpu().numpy()[None]}
    arms = sorted(p.stem for p in Path("runs24/51001").glob("*.safetensors"))
    for arm in arms:
        values = []
        for seed in range(51001, 51009):
            f = Path(f"runs24/{seed}/{arm}.safetensors")
            restore(model.block, load_file(f))
            values.append(infer(model, cache, np.arange(len(ids))))
        preds[arm] = np.stack(values)
    np.savez_compressed(name + "_predictions.npz", ids=ids, **preds)


if __name__ == "__main__":
    main()
