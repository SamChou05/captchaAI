"""Prepare motion descriptors and semantic-judge sheets from public pose records."""

import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CHAINS = [
    [0, 1, 4, 7, 10],
    [0, 2, 5, 8, 11],
    [0, 3, 6, 9, 12, 15, 24],
    [12, 13, 16, 18, 20, 22],
    [12, 14, 17, 19, 21, 23],
]


def draw(joints):
    im = Image.new("RGB", (150, 150), (245, 246, 246))
    d = ImageDraw.Draw(im)
    for body, color in zip(joints, [(190, 60, 26), (32, 77, 201)]):
        if not np.isfinite(body).all():
            continue
        xy = (body * 0.3).clip(-300, 450)
        for chain in CHAINS:
            d.line([tuple(v) for v in xy[chain]], fill=color, width=3)
        x, y = xy[15]
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    return im


def main():
    items = json.loads(Path("items.json").read_text())
    z = zipfile.ZipFile("pose-data.zip")
    photos = Path("panels")
    photos.mkdir(exist_ok=True)
    feats = []
    for r in items:
        src = json.loads(
            z.read("mesh_video_level_features/" + Path(r["name"]).stem + ".json")
        )
        if src["2D body joints (concat)"] is None:
            src["2D body joints (concat)"] = np.full(16200, np.nan)
            src["3D body joints (concat)"] = np.full(24300, np.nan)
            src["3D social pose features (mean+diff+std)"] = np.full(36, np.nan)
        p = np.array(src["2D body joints (concat)"], float).reshape(90, 2, 45, 2)
        im = Image.new("RGB", (900, 300), "white")
        im.paste(
            Image.open(f"images/{r['id']}.png").convert("RGB").resize((300, 300)),
            (0, 0),
        )
        for i, index in enumerate(np.rint(np.linspace(0, 89, 8)).astype(int)):
            im.paste(draw(p[index]), (300 + 150 * (i % 4), 150 * (i // 4)))
        im.save(photos / (str(r["id"]) + ".png"))
        j = np.asarray(src["3D body joints (concat)"], float).reshape(90, 2, 45, 3)[
            :, :, :24
        ]
        relative = j - j[:, :, :1]
        features = {
            "social": src["3D social pose features (mean+diff+std)"],
            "body": relative.mean(axis=(0, 1)).ravel(),
            "motion": np.r_[
                relative.std(axis=0).mean(axis=0).ravel(),
                abs(np.diff(relative, axis=0)).mean(axis=(0, 1)).ravel(),
            ],
        }
        # Two agents' relative spatial configuration across time, invariant to their order.
        gap = np.linalg.norm(j[:, 0] - j[:, 1], axis=-1)
        features["distance"] = np.r_[gap.mean(0), gap.std(0), gap.min(0), gap.max(0)]
        feats.append(features)
    out = {k: np.asarray([f[k] for f in feats], np.float32) for k in feats[0]}
    np.savez_compressed("pose.npz", **out)


if __name__ == "__main__":
    main()
