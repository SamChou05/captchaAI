"""Compute image-only descriptors and thumbnails from the original JPEG archive."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

FILE_HASH = "4964dd4c51359d693e83aff750a3dd9199928cae183b1756763fa0f74b3fc731"


def features(im):
    rgb = np.asarray(im.resize((80, 80), Image.Resampling.LANCZOS), dtype=float) / 255
    gray = rgb @ np.array([0.2126, 0.7152, 0.0722])
    rg = rgb[:, :, 0] - rgb[:, :, 1]
    yb = (rgb[:, :, 0] + rgb[:, :, 1]) * 0.5 - rgb[:, :, 2]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 0.02)
    gx = gray[:-1, 1:] - gray[:-1, :-1]
    gy = gray[1:, :-1] - gray[:-1, :-1]
    gradient = np.hypot(gx, gy)
    return np.r_[
        gray.mean(),
        gray.std(),
        sat.mean(),
        rg.mean(),
        yb.mean(),
        gradient.mean(),
        np.quantile(gray, [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]),
        np.quantile(sat, [0.25, 0.5, 0.9]),
        np.std(rg),
        np.std(yb),
        rgb.mean(axis=(0, 1)),
        rgb.std(axis=(0, 1)),
        np.mean(gray < 0.05),
        np.mean(gray > 0.95),
        np.mean(mx > 0.99),
        np.mean(mn < 0.01),
        np.quantile(gradient, [0.5, 0.95]),
        np.mean(mx - mn),
    ]


def run():
    src = Path("img_src.zip")
    dest = Path("cache/frames")
    dest.mkdir(exist_ok=True, parents=True)
    with src.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == FILE_HASH
    labels = []
    feats = []
    groups = []
    files = []
    with zipfile.ZipFile(src) as z:
        for name in sorted(z.namelist()):
            if not name.startswith("src/") or not name.lower().endswith(
                (".jpg", ".png", ".jpeg")
            ):
                continue
            raw = z.read(name)
            im = Image.open(io.BytesIO(raw))
            im.draft("RGB", (256, 256))
            im = im.convert("RGB")
            label = Path(name).stem
            labels.append(label)
            feats.append(features(im))
            g = np.array(
                im.convert("L").resize((16, 16), Image.Resampling.LANCZOS), float
            ).ravel()
            groups.append((g - g.mean()) / max(np.linalg.norm(g - g.mean()), 1e-9))
            path = dest / (label + ".jpg")
            im.resize((224, 224), Image.Resampling.LANCZOS).save(path, quality=94)
            files.append(str(path.resolve()))
    np.savez_compressed(
        "cache/descriptors.npz",
        ids=labels,
        features=np.array(feats, dtype="float32"),
        groups=np.array(groups, dtype="float32"),
    )
    Path("cache/frames.txt").write_text("\n".join(files) + "\n")
    print(len(labels))


if __name__ == "__main__":
    run()
