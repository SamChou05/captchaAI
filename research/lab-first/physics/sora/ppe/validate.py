"""Compare the MLX encoder with the pinned original two-thread CPU at reduced token count."""

import json
import sys
from pathlib import Path

import torch
from checks.physical_plausibility.attention import load_bundle

from predict import build, embed, head_score, inputs


@torch.inference_mode()
def main(path):
    torch.set_num_threads(2)
    head, _ = load_bundle("model.pt")
    source = build("cpu")
    port = build("mlx")
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    results = []
    for r in rows[:3]:
        x, w, _total = inputs(path.parent / r["path"], 4)
        ref = embed(source, x, "cpu")
        mlx = embed(port, x, "mlx")
        sim = torch.nn.functional.cosine_similarity(ref.float(), mlx.float(), dim=-1)
        results.append(
            {
                "id": r["id"],
                "frames": 4,
                "cosine_mean": float(sim.mean()),
                "cosine_min": float(sim.min()),
                "reference_logit": head_score(head, ref, w),
                "mlx_logit": head_score(head, mlx, w),
            }
        )
    Path("reduced_validation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
