"""Capacity-matched frozen feature heads. Keep all planned arms, final epoch only."""

from pathlib import Path
import csv, json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
DATA = ROOT / "data"
OUT = ROOT / "results"
SEEDS = range(5)
ARMS = (
    "binary",
    "binary_qwen",
    "binary_sample",
    "binary_shuffled",
    "binary_full",
    "binary_isolated",
    "binary_qwen_matched",
    "scalar",
    "scalar_qwen",
    "scalar_sample",
    "scalar_full",
)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
axis = (np.arange(16, dtype=np.float32) + 0.5) / 16
GRID = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(256, 2)


def gauss(p, sigma):
    return np.exp(-0.5 * ((p[:, None] - GRID[None]) ** 2).sum(axis=2) / sigma**2)


def load():
    items = list(csv.DictReader(open(DATA / "items.csv")))
    original_n = len(items)
    items += list(csv.DictReader(open(DATA / "sdg_items.csv")))
    n = len(items)
    arrays = dict(np.load(DATA / "targets.npz"))
    raw = {
        r["id"]: list(map(float, r["output"].split(",")))
        for r in map(json.loads, open(DATA / "qwen.jsonl"))
    }
    raw.update(
        {
            r["id"]: list(map(float, r["output"].split(",")))
            for r in map(json.loads, open(DATA / "sdg_qwen.jsonl"))
        }
    )
    points = np.array([raw[r["id"]] for r in items], np.float32) / [1000, 1000, 4]
    qxy = points[:, :2].astype("f")
    severity = points[:, 2].astype("f")
    train = np.array([r.get("split") == "train" for r in items])
    assert train.sum() == 512 and (~train).sum() == 955 + 128
    dino = np.concatenate(
        [np.load(WORK / "dino.npy"), np.load(WORK / "sdg/dino.npy")]
    ).astype("f")
    dino -= dino[train].mean(axis=(0, 1))
    dino /= np.maximum(dino[train].std(axis=(0, 1)), 1e-3)
    # All heads see identical image features, positional channels, VLM point and severity.
    xy = np.broadcast_to(GRID[None], (n, 256, 2))
    scalar_features = np.stack(
        [
            ((xy - 0.5) ** 2).sum(axis=-1),
            gauss(qxy, 0.07),
            gauss(qxy, 0.20),
            np.broadcast_to(severity[:, None], (n, 256)),
        ],
        axis=-1,
    )
    x = np.concatenate([dino, xy - 0.5, scalar_features], axis=-1)
    arrays["qxy"] = qxy[:original_n]
    arrays["severity"] = np.array(
        [1 - float(r["artifact_score"]) for r in items[:original_n]]
    )
    return x, arrays, train


def targets(data, arm, seed):
    n = len(data["present"])
    global_target = data["severity"] if arm.startswith("scalar") else data["present"]
    kind = arm.partition("_")[2]
    supervised = data["present"].copy()
    if kind == "full":
        y = data["map16"]
    elif kind in ("isolated", "qwen_matched"):
        supervised &= data["isolated"][seed, :, 0] != 0
        loc = data["isolated"][seed] if kind == "isolated" else data["qxy"]
        y = gauss(loc, 0.035)
    elif kind == "qwen":
        y = gauss(data["qxy"], 0.035)
    elif kind in ("sample", "shuffled"):
        pts = data["sparse"][seed].copy()
        if kind == "shuffled":
            pts[supervised] = np.random.default_rng(925 + seed).permutation(
                pts[supervised]
            )
        y = gauss(pts, 0.035)
    else:
        y = np.zeros((n, 256))
    y = y * supervised[:, None]
    y /= np.maximum(y.sum(axis=1, keepdims=True), 1e-12)
    return torch.tensor(
        global_target, dtype=torch.float32, device=DEVICE
    ), torch.tensor(y, dtype=torch.float32, device=DEVICE)


class Head(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, x):
        logit, value = self.net(x).unbind(-1)
        prediction = (value * logit.softmax(-1)).sum(-1)
        return logit, prediction


def fit(x, heldout, data, arm, seed):
    torch.manual_seed(seed + 481)
    model = Head(x.shape[-1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = np.random.default_rng(seed + 236)
    global_target, loc_target = targets(data, arm, seed)
    for epoch in range(12):
        for batch in np.array_split(rng.permutation(len(x)), len(x) // 32):
            ids = torch.as_tensor(batch, device=DEVICE)
            logits, score = model(x[ids])
            scalar = F.binary_cross_entropy_with_logits(score, global_target[ids])
            spatial = -(logits.log_softmax(-1) * loc_target[ids]).sum(
                -1
            ).mean() / np.log(256)
            opt.zero_grad()
            (scalar + spatial).backward()
            opt.step()
    out = []
    with torch.no_grad():
        for b in heldout.split(32):
            logits, score = model(b)
            coord = GRID[logits.argmax(-1).cpu().numpy()]
            out.append(np.column_stack((coord, score.cpu().numpy())))
    return np.concatenate(out)


def main():
    torch.set_num_threads(4)
    x, data, tr = load()
    x0 = torch.from_numpy(x[tr]).to(DEVICE)
    xt = torch.from_numpy(x[~tr]).to(DEVICE)
    rich = tr[: len(data["severity"])]
    train = {k: (v[:, rich] if v.ndim == 3 else v[rich]) for k, v in data.items()}
    print(len(x0), train["present"].sum(), DEVICE, flush=True)
    preds = {}
    for arm in ARMS:
        preds[arm] = np.stack([fit(x0, xt, train, arm, s) for s in SEEDS])
        np.savez_compressed(
            OUT / "predictions.npz", **{k: v[:, :955] for k, v in preds.items()}
        )
        np.savez_compressed(
            OUT / "external.npz", **{k: v[:, 955:] for k, v in preds.items()}
        )
        print(arm, flush=True)


if __name__ == "__main__":
    main()
