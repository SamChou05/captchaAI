"""An alternative shortlist selector using only the rank of the true category."""

import numpy as np
from behavior import outcomes, prior, probability
from dataset import WIDTH, Dataset
from scipy.special import softmax


def groups(data):
    rank = np.argsort(data.order) + 1
    bins = np.searchsorted(WIDTH, rank)
    mask = np.eye(len(WIDTH) + 1)[bins]
    return mask, mask[np.arange(data.n), data.gold].argmax(1)


def cell_table(data, mu):
    _, g = groups(data)
    return np.stack([mu[g == k].mean(0) for k in range(len(WIDTH) + 1)])


def fit(d, budget=128, draws=100):
    # Key rank is known when training. The eventual policy takes the mean over its estimated rank distribution.
    _, grp = groups(d)
    y = probability(d, prior(4), True)
    default = cell_table(d, y["final"])
    p = softmax(d.human + d.key_bonus[:, None] * d.truth, axis=-1)
    true = p[np.arange(d.n), d.gold]
    missing = (p[:, None] * ~d.inside).sum(-1)
    recover = np.where(d.cover, 0, true[:, None] / missing)
    correct = outcomes(d, "click") == d.gold[:, None]
    other = outcomes(d, "click") == 16
    qexpected = d.qmenu[np.arange(d.n)[:, None], np.arange(len(WIDTH)), d.gold[:, None]]
    estimators = dict(
        table_person=correct + other * recover,
        table_full=outcomes(d, "final") == d.gold[:, None],
        table_synthetic=y["final"],
        table_qwen=qexpected + d.qmenu[:, :, 16] * recover,
    )
    models = {"table_prior": default[None]}
    rng = np.random.default_rng(55123)
    for _ in range(draws):
        i = rng.choice(d.n, budget, replace=False)
        act = rng.integers(len(WIDTH), size=budget)
        count = np.full_like(default, 8.0)
        np.add.at(count, (grp[i], act), 1)
        for k, v in estimators.items():
            total = 8.0 * default
            np.add.at(total, (grp[i], act), v[i, act])
            models.setdefault(k, []).append(total / count)
    return {k: np.array(v) for k, v in models.items()}


def policies(d):
    models = fit(Dataset("train"))
    membership, idx = groups(d)
    posterior = (membership * d.machine[:, :, None]).sum(axis=1)
    for k, v in models.items():
        yield k, posterior @ v
