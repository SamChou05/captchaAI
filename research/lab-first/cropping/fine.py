"""Apply FGAesQ in its released two-image comparison mode."""

import hashlib
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
from clipmodel import build_model

from data import pairs


def load():
    d = torch.load("FGAesQ.pt", map_location="cpu", weights_only=True)
    # The FGAesQ release contains the entire CLIP state, so reuse it.
    state = {k.removeprefix("clip_model."): v for k, v in d.items() if k.startswith("clip_model.")}
    clip = types.ModuleType("clip")
    clip.load = lambda *args, **kwargs: (build_model(state), None)
    sys.modules["clip"] = clip
    from fga import FGAesQ

    model = FGAesQ()
    model.load_state_dict(d)
    return model.eval()


@torch.inference_mode()
def main():
    from utils.DiffToken import DiffToken

    torch.set_num_threads(1)
    m = load()
    engine = DiffToken(clip_model=m.clip_model, patch_selection="similarity")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    m.to(device)
    path = Path("fine.jsonl")
    done = (
        {r["key"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    with path.open("a") as out:
        for key, original, images in pairs():
            if key in done:
                continue
            seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            toks = engine.process_similarity_pair(*images, is_train=False, pair_id=key)
            batch = [torch.stack([toks[i], toks[i + 3]]).to(device) for i in range(3)]
            vals = m(*batch).reshape(-1).tolist()
            print(json.dumps({"key": key, "fine": vals}), file=out, flush=True)


if __name__ == "__main__":
    main()
