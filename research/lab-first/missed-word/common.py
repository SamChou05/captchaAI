"""Common inputs and grouped estimator for the missing-word study."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def rows(name):
    with Path(name + ".jsonl").open() as f:
        data = list(map(json.loads, f))
    lookup = {r["id"]: r for r in data}
    assert len(lookup) == len(data)
    return lookup


def read(dataset, ratings=3):
    records = []
    if dataset == "evalmuse":
        manifest, labels, vlm, codex = map(
            rows, ["manifest", "votes", "vision", "codex"]
        )
        assert (
            len(manifest) == 288
            and manifest.keys() == labels.keys() == vlm.keys() == codex.keys()
        )
        for i, (k, r) in enumerate(manifest.items()):
            count = len(r["words"])
            bits = np.array(labels[k]["rater_bits"][:ratings])
            assert np.isin(bits, [0, 1]).all()
            missed = 1.0 - bits
            ids = np.arange(count) + 1
            c = codex[k]
            q = np.array(vlm[k]["choice"])
            direct = np.array(vlm[k]["failure"])
            cm = np.isin(ids, c["missed"]).astype(float)
            picked = (ids == c["forced"]).astype(float)
            estimates = {
                "qwen": direct,
                "codex": picked,
                "qwen_choice": q[1:],
                "blend": (cm + direct) / 2,
            }
            features = np.stack(
                (direct, q[1:], logit(direct.clip(1e-5, 1 - 1e-5)), cm, picked), axis=1
            )
            records.append(
                {
                    **r,
                    "missed": missed,
                    "estimates": estimates,
                    "features": features,
                    "qwen_dist": q,
                    "codex_choice": c["choice"],
                    "other": i ^ 1,
                }
            )
        for r in records:
            alt = records[r["other"]]
            assert (alt["prompt"], alt["words"], alt["path"].split("/")[0]) == (
                r["prompt"],
                r["words"],
                r["path"].split("/")[0],
            )
            assert r["id"] != alt["id"]
    else:
        for r in rows("skill").values():
            rating = np.array(r["human"])
            # Target is the event a reviewer explicitly flags an omission.
            missed = (rating == "no").astype(float)
            scores = {"yes": 0, "no": 1, "unsure": 0.5, "unknown": 0.5}
            estimates = {
                m: np.array([scores[v] for v in labels])
                for m, labels in r["vlms"].items()
            }
            features = np.stack(list(estimates.values()), axis=1)
            estimates["blend"] = features.mean(1)
            records.append(
                {**r, "missed": missed, "estimates": estimates, "features": features}
            )
    categories = sorted({c for r in records for c in r["categories"]})
    for r in records:
        m = len(r["words"])
        looks = r["features"]
        fe = np.column_stack(
            [
                looks,
                np.broadcast_to(looks.mean(0), looks.shape),
                np.arange(m) / m,
                np.full(m, m),
                np.array(list(map(len, r["words"]))),
                np.equal.outer(r["categories"], categories).astype(float),
            ]
        )
        r["x"] = fe
        r["fold"] = (
            int(hashlib.sha256(("missed-word|" + r["prompt"]).encode()).hexdigest(), 16)
            % 5
        )
    return records


def fit(train, target, weight, test):
    # Weighted logistic regression on the held-out reviewer's binary flags.
    weight = weight / weight.sum()
    mu = weight @ train
    scale = np.sqrt(weight @ ((train - mu) ** 2)).clip(0.1)
    x = np.column_stack([np.ones(len(train)), (train - mu) / scale])
    xx = np.column_stack([np.ones(len(test)), (test - mu) / scale])

    def cost(w):
        z = x @ w
        grad = x.T @ (weight * (expit(z) - target))
        grad[1:] += 0.02 * w[1:]
        loss = weight @ (np.logaddexp(0, z) - z * target) + 0.01 * w[1:] @ w[1:]
        return loss, grad

    est = minimize(cost, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    assert est.success, est.message
    return expit(xx @ est.x)


def projected(misses):
    # Zero indicates no explicit miss; positive indices follow prompt order.
    present = np.flatnonzero(misses) + 1
    return present if len(present) else [0]


def top(scores):
    mask = scores == scores.max()
    return mask / mask.sum()


class Summary:
    def __init__(self, rows):
        prompts = sorted({r["prompt"] for r in rows})
        self.idx = {p: i for i, p in enumerate(prompts)}
        n = len(prompts)
        self.data = defaultdict(lambda: np.zeros((n, 2)))
        self.boot = np.random.default_rng(5534).multinomial(
            n, np.repeat(1 / n, n), 5000
        )

    def add(self, key, prompt, value, weight=1.0):
        self.data[key][self.idx[prompt]] += [value * weight, weight]

    def interval(self, totals):
        v, n = totals.T
        w = self.boot @ n
        vals = (self.boot @ v)[w > 0] / w[w > 0]
        return [v.sum() / n.sum(), *np.quantile(vals, [0.025, 0.975])]

    def report(self, contrasts=()):
        result = {k: self.interval(v) for k, v in self.data.items()}
        for a, b in contrasts:
            if a not in self.data or b not in self.data:
                continue
            aa, bb = self.data[a], self.data[b]
            assert np.allclose(aa[:, 1], bb[:, 1])
            result[a + " minus " + b] = self.interval(
                np.stack([aa[:, 0] - bb[:, 0], aa[:, 1]], axis=1)
            )
        return result
