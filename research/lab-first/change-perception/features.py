"""Specialist and geometric features of the image edit, plus picture-only checks."""

from types import ModuleType
from pathlib import Path
import csv, json, os, sys
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from transformers import AutoModel

torch.set_num_threads(2)
src = Path(os.getenv("UNISAL_ROOT", "unisal-master"))
weights = src / "training_runs/pretrained_unisal"
# Import the network directly, bypassing the author's training-only dependencies.
pkg = ModuleType("unisal")
pkg.__path__ = [str(src / "unisal")]
sys.modules["unisal"] = pkg
from unisal.model import UNISAL


def models():
    cfg = json.loads((weights / "UNISAL.json").read_text())
    cfg["cnn_cfg"]["pretrained"] = False
    uni = UNISAL(**cfg).eval()
    uni.load_best_weights(weights)
    dino = AutoModel.from_pretrained(
        os.environ["DINO_ROOT"], local_files_only=True
    ).eval()
    return uni, dino


def normalize(ims, size):
    a = np.stack(
        [
            np.asarray(x.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
            / 255
            for x in ims
        ]
    )
    a = (a - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    return torch.tensor(a).permute(0, 3, 1, 2)


def correct_point(x, y, item, patches):
    if item["study"] == "S":
        return any(
            (x - px) ** 2 + (y - py) ** 2 < r**2 for px, py, r in patches[item["item"]]
        )
    l, t, r, b = item["box"]
    return l <= x <= r and t <= y <= b


def peak(a):
    iy, ix = np.unravel_index(a.argmax(), a.shape)
    return (ix + 0.5) * 1024 / a.shape[1], (iy + 0.5) * 768 / a.shape[0]


@torch.inference_mode()
def features(item, patches, uni, dino):
    ims = [Image.open(item[k]).convert("RGB") for k in ["a", "b"]]
    a, b = [np.asarray(x.resize((256, 192)), dtype=np.float32) / 255 for x in ims]
    d = np.abs(b - a).mean(-1)
    blur = gaussian_filter(d, 3)
    l, t, r, bot = item["box"]
    yy, xx = np.mgrid[:192, :256] * 4 + 2
    mask = (xx >= l) & (yy >= t) & (xx <= r) & (yy <= bot)
    raw = d[mask]
    # Generic saliency model is given each frame independently.
    sal = (
        uni(
            normalize(ims, (384, 288))[:, None],
            target_size=(192, 256),
            source="SALICON",
        )
        .exp()
        .reshape(2, 192, 256)
        .numpy()
    )
    # DINO features compare both frames at each patch.
    last = dino(normalize(ims, (336, 252))).last_hidden_state
    dist = (1 - torch.nn.functional.cosine_similarity(last[0], last[1], dim=-1)).numpy()
    patch = dist[1:].reshape(18, 24)
    pd = np.asarray(Image.fromarray(patch).resize((256, 192)))
    x = (l + r) / 2048
    y = (t + bot) / 1536
    return dict(
        code=item["code"],
        pixel_hit=int(correct_point(*peak(blur), item, patches)),
        dino_hit=int(correct_point(*peak(patch), item, patches)),
        geom_size=np.log(mask.mean()),
        geom_central=np.hypot(x - 0.5, y - 0.5),
        geom_x=x,
        geom_y=y,
        pix_energy=np.log(raw.sum() + 0.01),
        pix_peak=float(blur[mask].max()),
        pix_mass=float((raw > 0.1).sum() / mask.size),
        pix_ratio=float(raw.sum() / d.sum()),
        pix_mean=float(raw.mean()),
        pix_detail=float(np.abs(a - gaussian_filter(a, (2, 2, 0))).mean()),
        sal_mass=float(np.log(1e-8 + sal[:, mask].sum(axis=1).mean())),
        sal_max=float(sal[:, mask].max() / sal.max()),
        sal_hit=float((sal * d[None])[:, mask].sum()),
        sal_shift=float(abs(sal[0] - sal[1])[mask].sum()),
        sem_global=float(dist[0]),
        sem_peak=float(pd[mask].max()),
        sem_local=float(pd[mask].mean()),
        sem_mass=float(pd[mask].sum() / pd.size),
    )


if __name__ == "__main__":
    uni, dino = models()
    patches = {}
    for row in csv.DictReader(open("roi.csv")):
        patches.setdefault(row["first_image"], []).append(
            [float(row[k]) for k in ("x", "y", "rad")]
        )
    with open("features.jsonl", "w") as out:
        for item in json.load(open("manifest.json")):
            print(
                json.dumps(features(item, patches, uni, dino), default=float),
                file=out,
                flush=True,
            )
