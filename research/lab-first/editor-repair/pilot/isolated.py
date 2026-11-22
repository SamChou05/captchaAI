"""Independent, single-image quality metrics and four-way consensus audit."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "restoration" / "specialists")
)
from metrics import get_model

ARMS = ("input", "human", "pal", "qwen")


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    models = {k: get_model(k) for k in ("topiq_nr", "musiq")}
    rows = sorted(Path("corenders").iterdir())
    assert len(rows) == 58
    scores = {}
    for folder in rows:
        images = np.stack(
            [np.asarray(Image.open(folder / (arm + ".png"))) for arm in ARMS]
        )
        x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float() / 255
        record = {}
        for name, model in models.items():
            # Batched inference. Each score uses a single image.
            v = model(x).view(4)
            if not scores:
                isolated = torch.stack([model(inp[None]).squeeze() for inp in x])
                torch.testing.assert_close(v, isolated, rtol=1e-5, atol=2e-5)
            record[name] = v.tolist()
        raw = images.astype("int16")
        record["rgb_distance"] = [int(np.abs(raw - i).sum()) for i in raw]
        scores[folder.name] = record
    path = Path(sys.argv[1])
    path.write_text(json.dumps(scores, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
