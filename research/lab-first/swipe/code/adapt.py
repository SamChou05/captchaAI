"""Small layout-specific residual decoder over FUTO's frozen features and CTC emissions."""

import sys

import numpy as np
import torch
from torch.nn import functional as F

from calibrate import data, features, reference, score, terms_for
from encode import Beam
from prepare import keyboard
from synth import OUT


def load(layout, source):
    d = np.load(OUT / f"{layout}_{source}_encode.npz")
    hidden = torch.from_numpy(d["hidden"])
    return (
        F.layer_norm(hidden, (hidden.shape[-1],)),
        torch.from_numpy(d["logits"]),
        d["ys"],
    )


def train(train, ids, targets):
    feat, base, labels = train
    labels = labels[ids]
    x = feat[ids]
    logits = base[ids]
    y = torch.cat([targets[v] for v in labels])
    lengths = torch.tensor([len(targets[v]) for v in labels])
    steps = torch.full_like(lengths, 32)
    output = logits.shape[-1]
    model = torch.nn.Linear(x.shape[-1], output)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(25):
        opt.zero_grad()
        delta = model(x)
        logp = (logits + delta).log_softmax(dim=-1).transpose(0, 1)
        loss = F.ctc_loss(logp, y, steps, lengths, blank=output - 1)
        loss = loss + 0.05 * (delta * delta).mean()
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    return model


def eval_model(model, layout, beam, test, w):
    h, logits, labels = test
    with torch.no_grad():
        logp = torch.log_softmax(logits + model(h), dim=-1).numpy()
    ids, value = beam.rank(logp)
    d = features(layout, ids, value), ids == labels[:, None]
    return score(d, w)


def targets_for(layout):
    keys = list(keyboard(layout))
    return [
        torch.tensor([keys.index(c) for c in term]) for term in terms_for(layout)[0]
    ]


def run(layout, w):
    test = load(layout, "test")
    beam = Beam(layout)
    targets = targets_for(layout)
    results = {"reference": score(data(layout, "test"), w)[None]}
    for kind in ("human", "geometry", "residual"):
        d = load(layout, kind)
        for count in (64, 192):
            for repeat in [1] if kind == "human" else [1, 8]:
                tag = (
                    kind
                    + ("8" if repeat == 8 else "")
                    + ("_large" if count == 192 else "")
                )
                pack = []
                for start in range(0, 192, count):
                    ids = np.arange(start, start + count)
                    if kind != "human":
                        ids = (ids[:, None] * 8 + np.arange(repeat)).flatten()
                    model = train(d, ids, targets)
                    pack.append(eval_model(model, layout, beam, test, w))
                results[tag] = np.stack(pack)
                print(layout, tag, np.mean(pack, axis=(0, 1)), flush=True)
    beam.close()
    np.savez_compressed(OUT / f"{layout}_adapter.npz", **results)


if __name__ == "__main__":
    w = reference()
    for key in sys.argv[1:] or ("german", "azerty", "spanish"):
        run(key, w)
