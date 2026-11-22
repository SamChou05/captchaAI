"""Small offline IQL agents trained from identical can-placement data."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EVIDENCE = Path(__file__).with_name("evidence.npz")


def mlp(n, o, width=128):
    return nn.Sequential(
        nn.Linear(n, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, o),
    )


def tensor(v):
    return torch.tensor(v, dtype=torch.float32)


def reward(mask, state, pair, label, seed):
    torch.manual_seed(seed)
    model = mlp(state.shape[-1], 1, 64)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    y = tensor(label)[mask]
    feats = pair[mask]
    for step in range(500):
        ids = torch.randint(len(y), (32,))
        scores = model(feats[ids]).squeeze(-1)
        means = scores.mean(-1)
        loss = (
            F.binary_cross_entropy_with_logits(means[:, 0] - means[:, 1], y[ids])
            + 0.005 * scores.square().mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        perstep = model(state).squeeze(-1)
        rank = model(pair).squeeze(-1).mean(-1)
        pred = torch.sigmoid(rank[:, 0] - rank[:, 1])
        lo, hi = torch.quantile(perstep, torch.tensor([0.01, 0.99]))
        r = ((perstep - lo) / (hi - lo).clamp(min=1e-6)).clip(0, 1)
    return r, pred.numpy()


def optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=3e-4)


def update(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def run(name, seed, steps=10000):
    torch.set_num_threads(1)
    out = Path("trained")
    out.mkdir(exist_ok=True)
    path = out / f"{name}_{seed}.npz"
    if path.exists():
        return
    start = time.monotonic()
    with np.load("policy_data.npz") as f:
        z = dict(f)
    mean = z["obs"].mean(axis=0)
    std = z["obs"].std(axis=0).clip(0.02, None)
    obs = tensor((z["obs"] - mean) / std)
    act = tensor(z["actions"])
    nxt = tensor((z["next"] - mean) / std)
    joint = torch.cat((obs, act), axis=-1)
    n, width = joint.shape
    pair = z["pairs"].copy()
    pair[..., : len(mean)] = (pair[..., : len(mean)] - mean) / std
    pred = np.zeros(0)
    if name.removesuffix("_raw") in ("dense", "sparse"):
        r = tensor(z[name.removesuffix("_raw")])
    elif name == "bc":
        r = None
    else:
        with np.load(EVIDENCE) as src:
            assert np.array_equal(src["id"], z["ids"])
            label = "choice__" + name.removesuffix("_raw")
            lab = src[label]
            mask = src["fold"] == "train"
        r, pred = reward(mask, joint, tensor(pair), lab, seed)
    if r is not None and not name.endswith("_raw"):
        r = r - 1
    discount = 0.99 * (1 - tensor(z["done"]))
    torch.manual_seed(seed)
    actor = mlp(obs.shape[1], act.shape[1])
    policy = optimizer(actor)
    q = nn.ModuleList([mlp(width, 1), mlp(width, 1)])
    qtarget = nn.ModuleList([mlp(width, 1), mlp(width, 1)])
    qtarget.load_state_dict(q.state_dict())
    qtarget.requires_grad_(False)
    value = mlp(obs.shape[1], 1)
    qo = optimizer(q)
    vo = optimizer(value)
    for step in range(steps):
        ix = torch.randint(n, (256,))
        s = obs[ix]
        weights = 1.0
        if name != "bc":
            sa = joint[ix]
            with torch.no_grad():
                low = torch.minimum(qtarget[0](sa), qtarget[1](sa)).squeeze(-1)
                target = r[ix] + discount[ix] * value(nxt[ix]).squeeze(-1)
            delta = low - value(s).squeeze(-1)
            loss = (torch.where(delta > 0, 0.7, 0.3) * delta.square()).mean()
            update(vo, loss)
            loss = (q[0](sa).squeeze(-1) - target).square().mean() + (
                q[1](sa).squeeze(-1) - target
            ).square().mean()
            update(qo, loss)
            with torch.no_grad():
                for a, b in zip(qtarget.parameters(), q.parameters()):
                    a.lerp_(b, 0.005)
                weights = (3 * delta.detach()).clamp(-12, np.log(100)).exp()
                weights = weights / weights.mean()
        loss = (weights * (actor(s).tanh() - act[ix]).square().mean(dim=-1)).mean()
        update(policy, loss)
    with torch.no_grad():
        assert torch.isfinite(loss)
        params = {k: p.numpy() for k, p in actor.state_dict().items()}
        np.savez_compressed(path, **params, mean=mean, std=std, pred=pred)
    print(name, seed, "time", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    for token in sys.argv[1:]:
        n, s = token.split(":")
        run(n, int(s))
