"""Fresh-label adaptation of a specialist, preserving its probability map as a prior."""

import csv, json, sys
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import GRID, gauss, DEVICE, SEEDS, DATA, OUT, WORK

FRESH = WORK / "fresh"
ARMS = (
    "one_crowd",
    "one_shuffled",
    "one_specialist",
    "specialist_peak",
    "qwen",
    "full_crowd",
)


def reduce(image):
    n = image.shape[0] // 16
    return image.reshape(16, n, 16, n).mean((1, 3)).ravel()


def dist(arr):
    return arr / np.maximum(arr.sum(-1, keepdims=True), 1e-8)


def get():
    initial = list(csv.DictReader(open(DATA / "fresh_items.csv")))
    digests = [
        hashlib.sha256(
            np.load(FRESH / "maps" / (r["id"] + ".npy")).tobytes()
        ).hexdigest()
        for r in initial
    ]
    counts = Counter(digests)
    retained = np.array([counts[h] == 1 for h in digests])
    rows = [r for r, k in zip(initial, retained) if k]
    audit = {
        h: dict(
            count=num,
            source_names=[r["filename"] for r, g in zip(initial, digests) if g == h][
                :3
            ],
        )
        for h, num in counts.items()
        if num > 1
    }
    (OUT / "fresh_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    train = np.array([r["split"] == "train" for r in rows])
    assert train.sum() == 80 and (~train).sum() == 82
    assert len({r["pixels_sha256"] for r in initial}) == 256
    (OUT / "fresh_test_ids.txt").write_text(
        "".join(r["id"] + "\n" for r in rows if r["split"] == "test")
    )
    sets = [
        {r["prompt_hash"] for r in rows if r["split"] == s} for s in ["train", "test"]
    ]
    assert not sets[0].intersection(sets[1])
    q = {
        r["id"]: list(map(float, r["output"].split(",")))
        for r in map(json.loads, open(DATA / "fresh_qwen.jsonl"))
    }
    t = {r["id"]: r for r in map(json.loads, open(DATA / "fresh_imagedoctor.jsonl"))}
    assert set(q) == set(t) == {r["id"] for r in initial}
    target = []
    native = []
    teacher = []
    teacher_xy = []
    vlm = []
    for r in rows:
        id = r["id"]
        scores = np.load(FRESH / "maps" / (id + ".npy")).astype(np.float32)
        assert scores.shape == (1024, 1024) and scores.max() > 0
        normalized = scores / scores.max()
        target.append(reduce(normalized))
        if r["split"] == "test":
            native.append(normalized.astype(np.float16))
        pri = t[id]["point"]
        if pri is None:
            # Give an existing automated tool a deployable fallback.
            pri = np.array(q[id][:2]) / 1000
            heat = gauss(pri[None], 0.05).reshape(16, 16)
        else:
            heat = np.load(FRESH / "doctor" / (id + ".npy"))
        teacher.append(reduce(heat))
        teacher_xy.append(pri)
        vlm.append(q[id][:2])
    teacher = np.array(teacher, dtype=np.float32)
    teacher_xy = np.array(teacher_xy, dtype=np.float32)
    vlm = np.asarray(vlm, dtype=np.float32) / 1000
    prior = dist(teacher + 0.001)
    x = np.load(FRESH / "dino.npy")[retained].astype(np.float32)
    x -= x[train].mean(axis=(0, 1))
    x /= np.maximum(x[train].std(axis=(0, 1)), 1e-3)
    xy = np.broadcast_to(GRID[None], (len(rows), 256, 2))
    x = np.concatenate(
        [x, xy - 0.5, gauss(vlm, 0.07)[:, :, None], teacher[:, :, None]], axis=-1
    )
    inputs = dict(
        crowd=dist(np.stack(target))[train],
        specialist=prior[train],
        qwen=vlm[train],
        peak=teacher_xy[train],
    )
    raw = {
        "center": np.full((1, (~train).sum(), 2), 0.5),
        "qwen_direct": vlm[None, ~train],
        "specialist_direct": teacher_xy[None, ~train],
        "specialist_16": GRID[prior[~train].argmax(-1)][None],
    }
    return train, x, prior, inputs, raw, np.array(native)


def draw(inputs, arm, seed):
    if arm == "full_crowd":
        return inputs["crowd"]
    if arm in ("one_shuffled", "one_crowd", "one_specialist"):
        rng = np.random.default_rng(729 + seed)
        source = "specialist" if arm == "one_specialist" else "crowd"
        # Draw one cell per calibration image using the mass in each grid square.
        q = inputs[source]
        pt = GRID[(q.cumsum(-1) < rng.random((len(q), 1))).sum(-1).clip(0, 255)]
        if arm == "one_shuffled":
            pt = rng.permutation(pt)
    else:
        pt = inputs["peak" if arm == "specialist_peak" else "qwen"]
    return dist(gauss(pt, 0.05))


def fit(x0, x1, p0, p1, target, seed):
    torch.manual_seed(seed + 111)
    residual = nn.Sequential(
        nn.Linear(x0.shape[-1], 32), nn.GELU(), nn.Linear(32, 1)
    ).to(DEVICE)
    torch.nn.init.zeros_(residual[-1].weight)
    opt = torch.optim.AdamW(residual.parameters(), lr=0.001)
    rng = np.random.default_rng(seed + 821)
    for epoch in range(12):
        order = rng.permutation(len(x0))
        for b in np.array_split(order, np.arange(32, len(x0), 32)):
            i = torch.as_tensor(b, device=DEVICE)
            pred = p0[i].log() + residual(x0[i]).squeeze(-1)
            label = 0.5 * (p0[i] + target[i])
            loss = -(pred.log_softmax(-1) * label).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = p1.log() + residual(x1).squeeze(-1)
        return GRID[pred.argmax(-1).cpu().numpy()]


def main():
    tr, x, prior, inputs, algorithms, truth = get()

    def tensor(x):
        return torch.as_tensor(x, device=DEVICE)

    args = (tensor(x[tr]), tensor(x[~tr]), tensor(prior[tr]), tensor(prior[~tr]))
    for name in ARMS:
        algorithms[name] = np.stack(
            [fit(*args, tensor(draw(inputs, name, s)), s) for s in SEEDS]
        )
    scores = {}
    for name, pt in algorithms.items():
        x, y = (pt * 1024).astype(int).clip(0, 1023).transpose(2, 0, 1)
        scores[name] = truth[np.arange(len(truth))[None], y, x].astype(np.float32)
    np.savez_compressed(OUT / "fresh_points.npz", **algorithms)
    np.savez_compressed(OUT / "fresh_scores.npz", **scores)
    print({k: v.mean().item() for k, v in scores.items()})


if __name__ == "__main__":
    main()
