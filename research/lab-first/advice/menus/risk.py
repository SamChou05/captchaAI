"""Exploratory case audit. Which known wrong suggestions do actual people accept?"""

import json
from pathlib import Path

import numpy as np
from behavior import prior, probability, template
from dataset import Dataset
from policy import interval
from scipy.special import softmax

BOOT = 1000


def vars(d):
    take = np.flatnonzero(~d.cover[:, 0])
    top = d.order[:, 0]
    i = np.arange(d.n)
    b = {
        f"odds{j}": 1 - probability(d, prior(j), True)["other"][:, 0]
        for j in (1, 4, 10)
    }
    historical = template(d, 10)[i, 0, top]
    # The true key is known in this audit. Act on the most consequential known mistakes.
    logq = softmax(d.human + d.key_bonus[:, None] * d.truth, axis=-1)
    qwen = d.qmenu[i, 0, top]
    x = np.array(
        [
            b["odds10"],
            qwen,
            d.machine[i, top],
            d.machine[i, d.gold],
            logq[i, d.gold],
            softmax(d.models[:, 0], axis=1)[i, top],
            d.cover[:, 1],
            d.cover[:, 2],
        ],
        float,
    ).T
    pair = np.stack([1 - d.grid(d.stats(r)["other"], r)[:, 0] for r in (0, 1)], 0)
    return (
        x[take],
        {k: v[take] for k, v in {**b, "qwen": qwen, "historical": historical}.items()},
        pair[:, take],
    )


def fit(src, dst):
    train, control, labels = vars(src)
    test, base, probe = vars(dst)
    pred = {k: v[None] for k, v in base.items()}
    seq = np.random.default_rng(3621)
    methods = {}
    for _ in range(100):
        ix = seq.choice(len(train), 64, replace=False)
        y = labels[:, ix].mean(0)
        q = {k: v[ix] for k, v in control.items()}
        targets = {
            "human": y,
            "synthetic": q["historical"],
            "qwen_student": q["qwen"],
            "shuffle": seq.permutation(y),
        }
        # Direct and partially pooled risk estimates.
        z = train[ix]
        mean = z.mean(0)
        scale = z.std(0).clip(1e-6)
        u = (z - mean) / scale
        v = (test - mean) / scale
        mat = v @ np.linalg.solve(u.T @ u + 32 * np.eye(len(scale)), u.T) + 1 / len(y)
        for k, t in targets.items():
            methods.setdefault(k, []).append(mat @ t)
        methods.setdefault("real_constant", []).append(np.full(len(test), y.mean()))
    pred.update({k: np.clip(v, 0, 1) for k, v in methods.items()})
    # Two distinct role assignments. Each query consumes only one rating of the item.
    for k in ["odds10", "historical"]:
        pred["vote_" + k] = 0.8 * base[k][None] + 0.2 * probe
    return pred


def truth(d):
    rng = np.random.default_rng(4393)
    idx = np.flatnonzero(~d.cover[:, 0])
    people = d.use
    worker = rng.exponential(size=(BOOT + 1, people["who"].max() + 1))
    worker[0] = 1.0
    rates = []
    for i in idx:
        ind = (people["item"] == i) & (people["arm"] == 0)
        wt = worker[:, people["who"][ind]]
        value = people["click"][ind] != 16
        rates.append((wt @ value) / wt.sum(1))
    n = len(idx)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), BOOT)])
    return np.array(rates).T, w


def score(p, y, w):
    brier = (w * ((p * p).mean(0)[None] + y * (1 - 2 * p.mean(0)[None]))).mean(1)
    rank = np.argsort(-p, axis=-1)
    sorted = np.take_along_axis(p, rank, axis=1)
    n = p.shape[1] // 4
    out = []
    for k in range(0, len(w), 20):
        wt = w[k : k + 20, rank]
        cutoff = (wt.cumsum(-1) >= n).argmax(-1, keepdims=True)
        last = np.take_along_axis(sorted[None], cutoff, axis=-1)
        over = sorted[None] > last
        same = sorted[None] == last
        fraction = (n - (wt * over).sum(-1)) / (wt * same).sum(-1)
        chosen = wt * (over + fraction[..., None] * same)
        out.extend((chosen * y[k : k + 20, rank]).sum(-1).mean(1) / n)
    return dict(brier=brier, priority=np.array(out))


def run():
    d = Dataset("test")
    pred = fit(Dataset("train"), d)
    y, w = truth(d)
    result = {k: score(p, y, w) for k, p in pred.items()}
    comp = [("human", k) for k in pred if k != "human"]
    comp += [("vote_" + k, k) for k in ["odds10", "historical"]]
    return dict(
        support=y[0].mean(),
        rated=y.shape[1],
        selected=y.shape[1] // 4,
        score={
            k: {m: float(v[0]) for m, v in row.items()} for k, row in result.items()
        },
        effects={
            a + "−" + b: {
                m: interval(x - result[b][m], 1 if m == "brier" else 100)
                for m, x in result[a].items()
            }
            for a, b in comp
        },
    )


if __name__ == "__main__":
    Path("risk.json").write_text(
        json.dumps(run(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
