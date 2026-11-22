"""Fit group-edit acceptance predictors on 128 other photos."""

import numpy as np

from inputs import folds

DRAWS = 100
LAMBDA = 64
AUTO = (
    "reader",
    "qwen",
    "reader_student",
    "qwen_student",
    "early_student",
    "prior",
    "prior_reader",
    "constant",
    "zero",
)
STANDING = ("raw", "raw_reader", "raw_prior")
HUMAN = ("human_student", "updated")
CONTROLS = ("shuffle", "similar_shuffle")


def array(data, key):
    return np.array([r[key] for r in data])


def rates(data, panel, key="bit"):
    return np.array([r["people"][panel][key].mean(0) for r in data])


def features(data, standing):
    out = array(data, "features")
    if standing:
        out = np.column_stack([out, rates(data, 0), rates(data, 0, "initial")])
    return out


def projection(x, dst, lam=LAMBDA):
    """Matrix taking outcome values at X to ridge estimates at dst."""
    mu = x.mean(0)
    sd = x.std(0).clip(1e-5)
    m = (x - mu) / sd
    forward = np.linalg.solve(m.T @ m + np.eye(m.shape[1]) * lam, m.T)
    return (dst - mu) / sd @ forward + 1 / len(x)


def sampled(rng, items):
    vals = [r["people"][1]["bit"] for r in items]
    return np.stack([v[rng.integers(len(v))] for v in vals])


def shuffled(rng, y, prev, new):
    out = y.copy()
    for k in range(3):
        # With many exact zeros, reduce the strata to zero vs positive for the early count.
        rates = prev[:, k]
        cut = np.unique(np.quantile(rates, [1 / 3, 2 / 3]))
        labels = np.searchsorted(cut, rates, side="left")
        group = labels * 3 + np.digitize(
            new[:, k], np.quantile(new[:, k], [1 / 3, 2 / 3])
        )
        for j in np.unique(group):
            mask = group == j
            out[mask, k] = rng.permutation(y[mask, k])
    return out


def single(train, test, standing, fold):
    x, z = features(train, standing), features(test, standing)
    old = rates(train, 0)
    max_data = projection(x, z)
    prior = max_data @ old
    fixed = dict(
        reader=array(test, "reader"),
        qwen=array(test, "qwen"),
        constant=np.broadcast_to(old.mean(0), (len(test), 3)).copy(),
        zero=np.zeros((len(test), 3)),
        prior=prior,
        prior_reader=(prior + array(test, "reader")) / 2,
    )
    if standing:
        raw = rates(test, 0)
        fixed.update(
            raw=raw, raw_reader=(raw + fixed["reader"]) / 2, raw_prior=(raw + prior) / 2
        )
    src = {k: array(train, k) for k in ["reader", "qwen"]}
    learned = {}
    rng = np.random.default_rng(1059 + fold)
    nprev = np.array([len(v["people"][0]["bit"]) for v in train])
    for _ in range(DRAWS):
        ix = rng.choice(len(train), 128, replace=False)
        human = sampled(rng, [train[h] for h in ix])
        action = projection(x[ix], z)
        control = shuffled(rng, human, old[ix], src["reader"][ix])
        y = dict(
            human_student=human,
            reader_student=src["reader"][ix],
            qwen_student=src["qwen"][ix],
            early_student=old[ix],
            shuffle=rng.permutation(human),
            similar_shuffle=control,
        )
        for k, v in y.items():
            learned.setdefault(k, []).append(action @ v)
        # Update standing training means with one new vote on 128 of the train photos.
        change = (human - old[ix]) / (1 + nprev[ix, None])
        learned.setdefault("updated", []).append(prior + max_data[:, ix] @ change)
    out = {k: v[None].copy() for k, v in fixed.items()}
    out.update({k: np.array(v) for k, v in learned.items()})
    valid = array(test, "valid_pair").astype(bool)
    for k, v in out.items():
        np.clip(v, 0, 1, out=v)
        v[:, ~valid, 2] = 0
    return out


def predict(source, new, standing):
    if new is not None:
        assert not (set(array(source, "id")) & set(array(new, "id")))
        return single(source, new, standing, 5)
    keys = array(source, "id")
    mapping = folds(keys)
    group = np.array([mapping[k] for k in keys])
    results = {}
    for k in range(5):
        train = [v for j, v in enumerate(source) if group[j] != k]
        test = [v for j, v in enumerate(source) if group[j] == k]
        res = single(train, test, standing, k)
        for name, v in res.items():
            if name not in results:
                results[name] = np.zeros((len(v), len(source), 3))
            results[name][:, group == k] = v
    return results
