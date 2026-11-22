"""Learn a one-region inspection decision from human or automatic training marks."""

from pathlib import Path
import json, re
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
W = ROOT / ".work"
D = ROOT / "data"
OUT = ROOT / "results"
axis = (np.arange(16, dtype="f") + 0.5) / 16
GRID = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(256, 2)
SEEDS = range(5)
ARMS = (
    "human_center",
    "human_uniform",
    "human_box",
    "shuffled",
    "qwen",
    "doctor",
    "doctor_map",
    "mixture",
)


def normalize(x):
    return x / np.maximum(1e-10, x.sum(axis=1, keepdims=True))


def gauss(points):
    d = GRID[None] - points[:, None]
    return normalize(np.exp(-0.5 * (d * d).sum(-1) / 0.06**2))


def reduce_map(x):
    n = x.shape[0] // 16
    return x.reshape(16, n, 16, n).mean((1, 3)).reshape(-1)


def models(rows):
    q = {s["id"]: s for s in map(json.loads, open(D / "qwen.jsonl"))}
    doc = {s["id"]: s for s in map(json.loads, open(D / "imagedoctor.jsonl"))}
    ids = [r["id"] for r in rows]
    assert set(q) == set(ids) and set(ids[:256]) <= set(doc) and len(ids) == 512

    def point(r):
        if r["point"]:
            return r["point"]
        found = re.search(r'"bbox_2d"\s*:\s*(\[[^\]]+\])', r["raw"])
        if found:
            x, y, u, v = json.loads(found.group(1))
            return [(x + u) / 2000, (y + v) / 2000]
        return [0.5, 0.5]

    qpts = np.array([point(q[i]) for i in ids], dtype="f")
    dpts = np.array(
        [(doc.get(i, {}).get("point") or [0.5, 0.5]) for i in ids], dtype="f"
    )
    p = W / "doctor"
    # Only training-time teacher maps enter the learned policies.
    cache = D / "teacher_grid.npz"
    if (p / (ids[0] + ".npy")).exists() or not cache.exists():
        maps = np.stack(
            [
                reduce_map(np.load(p / (i + ".npy")))
                if doc[i]["point"]
                else np.zeros(256, dtype="f")
                for i in ids[:256]
            ]
        )
        np.savez_compressed(cache, ids=ids[:256], maps=maps)
    else:
        saved = np.load(cache)
        assert saved["ids"].tolist() == ids[:256]
        maps = saved["maps"]
    heat = np.concatenate([maps, np.zeros_like(maps)])
    assert heat.shape == (512, 256) and np.isfinite(heat).all()
    return qpts, dpts, normalize(heat + 0.001)


def rectangle(box):
    lo = np.maximum(GRID[None] - 1 / 32, box[:, None, :2])
    hi = np.minimum(GRID[None] + 1 / 32, box[:, None, 2:])
    return normalize(np.maximum(0, hi - lo).prod(axis=-1))


def labels(arm, state, seed):
    boxes = state["box"]
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    rng = np.random.default_rng(seed + 371)
    if arm in ("add_random32", "add_disagreement32"):
        if arm == "add_random32":
            which = rng.choice(len(boxes), 32, replace=False)
        else:
            delta = np.linalg.norm(state["qwen"] - state["doctor"], axis=1)
            which = np.argsort(-delta, kind="stable")[:32]
        target = state["prior"].copy()
        target[which] = gauss(center[which])
        return target
    if arm == "human_box":
        return rectangle(boxes)
    if arm == "mixture":
        return state["prior"]
    if arm == "doctor_map":
        return state["heat"]
    if arm == "human_center":
        point = center
    elif arm == "shuffled":
        point = rng.permutation(center)
    elif arm == "human_uniform":
        point = rng.uniform(boxes[:, :2], boxes[:, 2:]).astype("f")
    else:
        point = state[arm]
    return gauss(point)


def train(x_train, x_test, p_train, target, seed):
    torch.manual_seed(seed + 714)
    net = nn.Sequential(nn.Linear(x_train.shape[-1], 32), nn.GELU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    rng = np.random.default_rng(564 + seed)
    # Direct learned head. Qwen's estimate is a feature. Distill the specified
    # target as a distribution, with 20% regularization toward the common prior.
    target = 0.8 * torch.from_numpy(target) + 0.2 * p_train
    for epoch in range(12):
        order = rng.permutation(len(target))
        for b in np.array_split(order, len(order) // 32):
            logits = net(x_train[b]).squeeze(-1)
            loss = -(logits.log_softmax(-1) * target[b]).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        weights = torch.cat([net(b).squeeze(-1) for b in x_test.split(32)])
        return GRID[weights.argmax(-1).numpy()]


def main():
    torch.set_num_threads(4)
    rows = list(map(json.loads, open(W / "items.jsonl")))
    tr = np.array([r["split"] == "train" for r in rows])
    assert tr.sum() == 256 and tr[:256].all()
    test = ~tr
    workers = [r["worker"] for r in rows]
    assert not set(workers[:256]) & set(workers[256:])
    tokens = np.load(W / "tokens.npy").astype("f")
    assert np.isfinite(tokens).all()
    q, d, heat = models(rows)
    prior = 0.5 * (gauss(q) + heat)
    boxes = np.array([r["box"] for r in rows], dtype="f")
    state = dict(box=boxes, prior=prior, qwen=q, doctor=d, heat=heat)
    xy = np.broadcast_to(GRID[None], (len(rows), 256, 2)) - 0.5
    # Scale automatic location features to comparable unit height.
    qfeat = gauss(q) / gauss(q).max(axis=1, keepdims=True)
    x = np.concatenate(
        [tokens, xy, (xy**2).sum(-1, keepdims=True), qfeat[:, :, None]], axis=-1
    )
    baseline = dict(
        center=np.full((1, test.sum(), 2), 0.5),
        qwen_direct=q[None, test],
        motion=GRID[tokens[test, :, -1].argmax(-1)][None],
    )
    result = baseline.copy()
    for count in [32, 256]:
        prefix = {k: v[:count] for k, v in state.items()}
        stationary = GRID[labels("human_center", prefix, 0).mean(0).argmax()]
        result[f"fixed_{count}"] = np.tile(stationary, (1, test.sum(), 1))
        mu = x[:count].mean(axis=(0, 1))
        std = x[:count].std(axis=(0, 1)).clip(1e-3)
        inputs = [
            torch.from_numpy(arr)
            for arr in ((x[:count] - mu) / std, (x[test] - mu) / std, prior[:count])
        ]
        extra = ("add_random32", "add_disagreement32") if count == 256 else ()
        for arm in ARMS + extra:
            pts = [train(*inputs, labels(arm, prefix, s), s) for s in SEEDS]
            result[arm + "_" + str(count)] = np.stack(pts)
        print(count, "complete", flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "locations.npz", **result)


if __name__ == "__main__":
    main()
