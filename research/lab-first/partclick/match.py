"""RoMa v2 correspondences on the offline paired render benchmark."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from romav2 import RoMaV2


def main():
    torch.set_num_threads(2)
    torch.manual_seed(590)
    model = RoMaV2()
    points = {
        k: {
            r["id"]: r["xy"]
            for r in map(json.loads, Path(k + ".jsonl").read_text().splitlines())
        }
        for k in ["spout", "lid"]
    }
    with open("matches.jsonl", "w") as file:
        for a in sorted(Path("images").glob("m*v*.png")):
            b = a.with_name(a.stem[:3] + f"{(int(a.stem[-2:]) + 4) % 24:02}.png")
            output = model.match(a, b)
            xy = (output["warp_AB"] + 1) * 0.5
            tensor = torch.cat([xy, output["overlap_AB"]], dim=-1).permute(0, 3, 1, 2)
            field = torch.nn.functional.interpolate(
                tensor.float(), (378, 378), mode="bilinear", align_corners=False
            )
            field = field[0].cpu().numpy()
            im = np.asarray(Image.open(a))
            quality = np.where(np.min(im, axis=2) < 245, field[-1], -np.inf)
            y, x = np.unravel_index(quality.argmax(), quality.shape)
            anchor = {"unprompted": [int(x), int(y)]}
            for label in points:
                item = points[label][a.stem]
                if item:
                    anchor[label] = item[0]
            row = {}
            for key, p in anchor.items():
                x, y = np.clip(np.rint(p).astype(int), 0, 377)
                q = field[:2, y, x] * 378 - 0.5
                row[key] = [p, q.tolist()]
            print(
                json.dumps({"id": a.stem, "other": b.stem, "clicks": row}),
                file=file,
                flush=True,
            )
            del output, tensor, field


if __name__ == "__main__":
    main()
