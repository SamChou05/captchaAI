"""Evidence under randomized show/hide conditions on the same image with warning fixed."""

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

FORMS = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]


def codex(hint):
    with open("reader/answers.csv") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 80
    vals = np.array([list(map(float, r[:8])) for r in rows])
    assert np.all(vals[:, 0] == np.arange(1, 81))
    v = vals[:, 1:] / 100
    assert np.min(v) >= 0 and np.max(v) <= 1
    responses = v[:, 1:].reshape(80, 3, 2)
    assert np.max(responses.sum(-1)) <= 1.000001
    options = np.concatenate(
        [
            1 - responses.sum(-1, keepdims=True),
            responses[:, :, 1:],
            responses[:, :, :1],
        ],
        -1,
    )
    full = np.stack([options[:, 0], options[np.arange(80), 2 - hint]], 1)
    return v[:, 0], np.stack([full, full], 1)


def qwen():
    rows = np.full((80, 2, 2, 2, 5), np.nan)
    for s in Path("qwen.jsonl").read_text().splitlines():
        v = json.loads(s)
        k = tuple(v["info"])
        assert not np.isfinite(rows[k]).any()
        rows[k] = v["scores"]
    assert np.isfinite(rows).all()
    p = softmax(rows, axis=-1)
    labels = np.stack(
        [p[:, :, :, :, :2].sum(-1), p[:, :, :, :, 2], p[:, :, :, :, 3:].sum(-1)], -1
    )
    animal = labels[:, 0, 0, 0, -1] + 0.5 * labels[:, 0, 0, 0, 1]
    return animal, labels[:, :, :, 1], labels[:, :, :, 0]


class Study:
    def __init__(self):
        for k, v in np.load("data.npz").items():
            setattr(self, k, v)
        self.qwen, self.sim, self.direct = qwen()
        self.reader, self.forecast = codex(self.hint)
        self.md = np.array(json.loads(Path("detector.json").read_text()))
        assert self.md.shape == (80,)
        self.i, self.warning, self.valid = self.matched()
        self.fold = (self.station % 5)[self.i]
        self.weight = 1 / np.bincount(self.i)[self.i]
        self.correct = np.where(
            self.gold[:, None] == 1, self.answer > 3, self.answer < 3
        )
        self.unsure = self.answer == 3
        self.forecasts = {
            k: v[self.i, self.warning]
            for k, v in [("reader", self.forecast), ("qwen", self.sim)]
        }
        self.forecasts["blend"] = (
            self.forecasts["reader"] + self.forecasts["qwen"]
        ) / 2
        self.posterior = self.calibrated(True)
        self.generalist = self.calibrated(False)

    def calibrated(self, detector):
        X = np.column_stack([self.reader, self.qwen, self.hint, self.score])
        if detector:
            X = np.column_stack([X, self.md])
        p = np.empty(80)
        for k in range(5):
            dst = self.station % 5 == k
            x = (X - X[~dst].mean(0)) / X[~dst].std(0).clip(1e-4)
            fit = LogisticRegression(C=0.2).fit(x[~dst], self.gold[~dst])
            p[dst] = fit.predict_proba(x[dst])[:, 1]
        return p

    def matched(self):
        photos = []
        warns = []
        valid = []
        for i, row in enumerate(self.condition):
            for w in [0, 1]:
                if {2 * w, 2 * w + 1}.issubset(set(row)):
                    photos.append(i)
                    warns.append(w)
                    valid.append(np.stack([row == 2 * w, row == 2 * w + 1]))
        return np.array(photos), np.array(warns), np.stack(valid)

    def target(self, rate, people, weights=None):
        # Within one item and warning level, aggregate behavior for each hint arm.
        ids = self.i
        keep = self.valid[:, :, self.form] & people[None, None, :]
        assert np.all(keep.sum(-1) > 0)
        y = rate[ids, None, :] * keep
        if weights is None:
            return y.sum(-1) / keep.sum(-1)
        return np.einsum(
            "iaj,bj->bia", y.astype(float), weights, optimize=True
        ) / np.einsum("iaj,bj->bia", keep.astype(float), weights, optimize=True)

    def design(self, animal):
        key = animal[self.i]
        hint = self.hint[self.i]
        agrees = np.where(hint, key, 1 - key)

        def accuracy(pred):
            return (1 - key[:, None]) * pred[:, :, 0] + key[:, None] * pred[:, :, 2]

        expect = {k: accuracy(v) for k, v in self.forecasts.items()}
        delta = {k: v[:, 1] - v[:, 0] for k, v in expect.items()}
        hidden = expect["blend"][:, 0]
        mechanism = 0.2 * (agrees - hidden)
        # Linear dependence on the latent reference label makes features at p(y)
        # the expectation of features at either gold label.
        x = np.column_stack(
            [
                np.ones(len(key)),
                agrees,
                hint,
                self.warning,
                key,
                hidden,
                delta["reader"],
                delta["qwen"],
                self.forecasts["blend"][:, 0, 1],
            ]
        )
        return dict(
            x=x,
            agrees=agrees,
            delta=delta,
            hidden=hidden,
            expected=expect,
            mechanism=mechanism,
        )


def pools(d, fold):
    idx = np.flatnonzero(d.fold != fold)
    possible = {}
    freq = np.zeros(len(d.i))
    for i, j in combinations(range(4), 2):
        ab = d.valid[idx, 1, i] & d.valid[idx, 0, j]
        ba = d.valid[idx, 0, i] & d.valid[idx, 1, j]
        chosen = idx[ab | ba]
        assert len(chosen) > 0
        freq[chosen] += 1 / (6 * len(chosen))
        possible[(i, j)] = chosen
    return possible, freq


def sample(d, rot, fold, n, rng):
    # Each block of four people uses two counterbalanced pairs from different forms.
    assert n % 4 == 0 and n <= 128
    count = n // 4
    roles = np.arange(4)
    allowed = d.partition != rot
    who = np.stack(
        [
            rng.choice(np.flatnonzero(allowed & (d.form == r)), count, replace=False)
            for r in roles
        ]
    )
    choices, freq = pools(d, fold)
    pairs = np.array(FORMS)[rng.integers(3, size=count)].reshape(-1, 2)
    cols = np.repeat(np.arange(count), 2)
    first, second = pairs.T
    idx = np.array([rng.choice(choices[(i, j)]) for i, j in pairs])
    swap = d.valid[idx, 0, first]
    h1 = who[np.where(swap, first, second), cols]
    s1 = who[np.where(swap, second, first), cols]
    assert len(set(h1) | set(s1)) == n and np.all(d.fold[idx] != fold)
    assert d.valid[idx, 0, d.form[h1]].all() and d.valid[idx, 1, d.form[s1]].all()
    m = d.i[idx]
    return idx, d.correct[m, h1].astype(float), d.correct[m, s1].astype(float), freq
