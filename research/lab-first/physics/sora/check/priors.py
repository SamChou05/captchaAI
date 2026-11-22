"""Estimate response distributions from no-prompt video scores using group folds."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

RATING = np.arange(1, 6, dtype=float)
POS = (RATING >= 4).astype(float)


def prepare():
    source = Path("../dataset.npz")
    d = dict(np.load(source))
    assert len(d["ids"]) == 180 and not set(d["ids"]) & {"147", "150"}
    names = d["rating_names"].tolist()
    keep = [v for v in names if v not in ("prompt_only", "premise")]
    d["rating_names"] = np.array(keep)
    d["ratings"] = d["ratings"][:, [names.index(x) for x in keep]]
    hashes = {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}
    for name in ("qwen_full", "qwen_short"):
        p = Path("../controls") / (name + ".jsonl")
        by = {v["id"]: v["p"] for v in map(json.loads, p.open())}
        d[name + "_prob"] = np.array([by[k] for k in d["ids"]])
        hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    path = Path("../ppe/predictions.jsonl")
    ppe = {r["id"]: r for r in map(json.loads, path.open())}
    assert len(ppe) == 180 and "ppe" in keep
    d["ratings"][:, keep.index("ppe")] = [-ppe[k]["bad_logit"] for k in d["ids"]]
    d["ppe_accept"] = np.array([ppe[k]["accepted"] for k in d["ids"]])
    d["ppe_frames"] = 64
    hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    np.savez_compressed("evidence.npz", **d)
    Path("source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")


def load():
    d = dict(np.load("evidence.npz"))
    d["z"] = dict(zip(d["rating_names"], d["ratings"].T))
    d["n"] = d["counts"].sum(1)
    d["freq"] = d["counts"] / d["n"][:, None]
    for g in np.unique(d["groups"]):
        assert len(np.unique(d["folds"][d["groups"] == g])) == 1
    return d


def normalize(k, ix):
    k = k.astype(float)
    mu = k[:, ix].mean(1)
    z = k - mu[:, None] - mu[None, :] + mu[ix].mean()
    return z / (np.mean(np.diag(z)[ix]) + 1.0e-10)


def kernels(d, ix, omit):
    xs = [x for k, x in d["z"].items() if not omit or not k.startswith(omit)]
    if omit != "qwen":
        xs += [d[name + "_prob"][:, 3:].sum(1) for name in ("qwen_full", "qwen_short")]
    x = np.column_stack(xs)
    x = (x - x[ix].mean(0)) / np.maximum(x[ix].std(0), 1.0e-8)
    score = x @ x.T / x.shape[1]
    v = np.diag(score) * 0.5
    rbf = normalize(np.exp(np.minimum(0.0, score - v[:, None] - v[None, :])), ix)
    similarity = [
        normalize(d[name], ix) for name in ("dino", "pe", "vjepa") if name in d
    ]
    visual = np.mean(similarity, axis=0)
    return {
        "scores": score,
        "mixed": 0.4 * score + 0.2 * rbf + 0.4 * visual,
        "visual": visual,
    }


def project(x):
    z = np.maximum(x, 1.0e-10)
    return z / z.sum(-1, keepdims=True)


def fit(d, train, omit):
    y = d["freq"][train]
    mean = y.mean(0)
    result = {"mean": np.broadcast_to(mean, d["freq"].shape).copy()}
    for name, k in kernels(d, train, omit).items():
        eig, v = eigh(k[train][:, train])
        coef = v.T @ (y - mean)
        kx = k[:, train] @ v
        for penalty in (1, 10, 100):
            result[name + str(penalty)] = project(
                mean + kx @ (coef / (eig[:, None] + penalty))
            )
    return result


def crossfit(d, omit=None):
    # Fit both f and the residual covariance using inner OOF predictions.
    # Fixed training clips supply all their archived judgments.
    n = len(d["n"])
    fold = d["folds"]
    outer = np.zeros((n, 5))
    inner = {}
    configs = {}
    for f in range(5):
        train = fold != f
        candidate = {}
        for g in (i for i in range(5) if i != f):
            val = fold == g
            estimates = fit(d, train & ~val, omit)
            for k, v in estimates.items():
                if k not in candidate:
                    candidate[k] = np.zeros((n, 5))
                candidate[k][val] = v[val]
        scores = {}
        for k, v in candidate.items():
            err = v[train] - d["freq"][train]
            scores[k] = np.mean((err @ POS) ** 2 + (err @ (RATING / 3)) ** 2)
        winner = min(scores, key=scores.get)
        configs[f] = winner
        inner[f] = candidate[winner][train]
        outer[~train] = fit(d, train, omit)[winner][~train]
    return outer, inner, configs


def boot(d):
    group, ix = np.unique(d["groups"], return_inverse=True)
    m = len(group)
    w = np.random.default_rng(7323).multinomial(m, np.ones(m) / m, size=5000)
    return np.vstack([np.ones(len(ix)), w[:, ix]])


def interval(x):
    return [float(x[0]), *np.nanquantile(x[1:], [0.025, 0.975]).tolist()]


def write(file, out):
    Path(file).write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
