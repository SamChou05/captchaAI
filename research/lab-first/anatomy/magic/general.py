"""Extract frozen Qwen3.5 hand assessment scores and image-conditioned features."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from qwen import Judge

from panel import BASE, DETAIL, WORK, render


def run(checkpoint, file):
    rows = json.loads(Path(file).read_text())
    for mode in ["zoom", "full"]:
        judge = Judge(checkpoint, (DETAIL if mode == "zoom" else "") + BASE)
        folder = WORK / "qwen" / mode
        folder.mkdir(parents=True, exist_ok=True)
        jobs = [r for r in rows if not (folder / (r["file"] + ".npz")).exists()]
        for i in range(0, len(jobs), 4):
            batch = jobs[i : i + 4]
            images = []
            for row in batch:
                if mode == "zoom":
                    im = render(row)
                else:
                    im = (
                        Image.open(WORK / "candidates" / row["file"])
                        .convert("RGB")
                        .resize((576, 576), Image.Resampling.LANCZOS)
                    )
                images.append(im)
            scores, mass, features = judge.score(images)
            for r, v, h, x in zip(batch, scores, mass, features, strict=True):
                np.savez(
                    folder / (r["file"] + ".npz"),
                    logit=float(v[0] - v[1]),
                    mass=h,
                    feature=x,
                )
            if i % 32 == 0:
                print(mode, i, flush=True)


def export(file):
    rows = json.loads(Path(file).read_text())
    sizes = [Image.open(WORK / "candidates" / r["file"]).size for r in rows]
    arrays = dict(sizes=np.array(sizes), files=np.array([r["file"] for r in rows]))
    for mode in ["zoom", "full"]:
        features = []
        scores = []
        mass = []
        for row in rows:
            with np.load(WORK / "qwen" / mode / (row["file"] + ".npz")) as z:
                scores.append(z["logit"])
                mass.append(z["mass"])
                features.append(z["feature"])
        h = np.asarray(features, np.float32)
        arrays[mode] = h @ h.T
        arrays[mode + "_score"] = np.array(scores)
        arrays[mode + "_mass"] = np.array(mass)
    np.savez_compressed("general.npz", **arrays)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
    export(sys.argv[2])
