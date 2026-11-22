"""Model reported category after an assistant proposes a shortlist."""

import numpy as np
from dataset import WIDTH
from scipy.optimize import minimize
from scipy.special import softmax

# Bias odds by 10 for categories displayed on the short list initially.
PRIOR = np.array([1.0, 0.0, np.log(10.0), 0.0, 0.0])
SCALE = np.array([0.6, 1.0, 2.0, 1.0, 1.0])


def prior(weight):
    x = PRIOR.copy()
    x[2] = np.log(weight)
    return x


def features(d):
    t = d.truth.astype(float)
    base = d.human + d.key_bonus[:, None] * t
    base = base - base.mean(1, keepdims=True)
    # The true key is available in a scored training item. When deploying with
    # an unknown key, score each possible key and integrate over the posterior.
    return np.stack(
        np.broadcast_arrays(
            base[:, None],
            t[:, None],
            d.inside,
            d.inside * np.log2(WIDTH)[None, :, None],
            d.top[:, None],
        ),
        axis=-1,
    )


def norm(v):
    return v / v.sum(axis=-1, keepdims=True).clip(1e-18)


def coarsen(p, inside):
    other = (p * ~inside).sum(-1, keepdims=True)
    return np.concatenate([p * inside, other], axis=-1)


def probability(d, beta, key=False):
    """Calculate human choice probabilities marginalizing over unknown true class."""
    a, v, b, w, r = beta
    inside = d.inside
    logits = (
        a * d.human[:, None]
        + (b + w * np.log2(WIDTH))[None, :, None] * inside
        + r * d.top[:, None]
    )
    base = softmax(logits, axis=-1)
    # Conditional on gold class t its mass is multiplied by factor. Compute
    # P(chosen=t) and P(Other) analytically for each possible t.
    factor = np.exp(a * d.key_bonus + v)[:, None, None]
    den = 1 + base * (factor - 1)
    correct = base * factor / den
    outside = (
        (base * ~inside).sum(-1, keepdims=True) + base * ~inside * (factor - 1)
    ) / den
    posterior = d.truth if key else d.machine

    def average(v):
        return (posterior[:, None] * v).sum(-1)

    return dict(
        final=average(correct),
        immediate=average(correct * inside),
        grade=average(np.where(inside, correct, outside)),
        other=average(outside),
    )


def minimize_loss(loss):
    def penalized(x):
        fun, grad = loss(x)
        b = (x - PRIOR) / SCALE
        return fun + 0.5 * (b @ b), grad + b / SCALE

    r = minimize(
        penalized,
        PRIOR,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.01, 4), (-8, 8), (-6, 12), (-7, 7), (-7, 7)],
        options={"ftol": 1e-9, "maxiter": 100},
    )
    assert r.success, r.message
    return r.x


def belief(x, beta):
    return softmax(x @ beta, axis=-1)


def fit_category(x, inside, target):
    # Target columns 0–15 contain exact answers and 16 denotes a censored Other choice.
    width = x.shape[-1]
    flat = x.reshape(-1, width)

    def loss(beta):
        p = belief(x, beta)
        out = p * ~inside
        q = out.sum(1, keepdims=True).clip(1e-27)
        diff = p - target[:, :16] - out / q * target[:, 16:]
        val = (
            -(target[:, :16] * np.log(p.clip(1e-27))).sum()
            - (target[:, 16:] * np.log(q)).sum()
        )
        return val, flat.T @ diff.ravel()

    return minimize_loss(loss)


def grade_mask(inside, truth):
    covered = (inside & truth).any(-1, keepdims=True)
    return np.where(covered, truth, ~inside)


def fit_grade(x, inside, truth, target):
    passes = grade_mask(inside, truth)
    mask = passes == target[:, None]
    width = x.shape[-1]

    def loss(beta):
        p = belief(x, beta)
        prob = p * mask
        loss = -np.log(prob.sum(1).clip(1e-27)).sum()
        diff = p - norm(prob)
        return loss, x.reshape(-1, width).T @ diff.ravel()

    return minimize_loss(loss)


def fit_passed(features, passes, picked):
    # The attempted IDs and outcomes that failed are discarded. Only the
    # eligible scored bank, the uniform design, and the accepted contexts remain.
    width = features.shape[-1]
    x = features.reshape(-1, 16, width)
    mask = passes.reshape(-1, 16)
    if len(picked) == 0:
        return PRIOR.copy()
    freq = np.bincount(picked, minlength=len(x))

    def loss(beta):
        p = belief(x, beta)
        partial = p * mask
        keep = partial.sum(1).clip(1e-27)
        # Conditional on acceptance, contexts occur with probability proportional
        # to their propensity to pass under a uniform exposure distribution.
        loss = -np.log(keep[picked]).sum() + len(picked) * np.log(keep.mean())
        wt = freq - len(picked) * keep / keep.sum()
        diff = wt[:, None] * (p - norm(partial))
        return loss, x.reshape(-1, width).T @ diff.ravel()

    return minimize_loss(loss)


def template(d, weight):
    # Assume an estimated choice under a shortlist. Use actual unaided votes,
    # mildly smoothed using the unaided behavior model to permit missing labels.
    base = softmax(d.human + d.key_bonus[:, None] * d.truth, axis=1)
    raw = (d.history + 2 * base)[:, None, :]
    return coarsen(norm(raw * np.where(d.inside, weight, 1.0)), d.inside)


def onehot(x):
    return np.eye(17)[x]


def outcomes(d, col):
    tab = d.use
    ret = np.zeros((d.n, len(WIDTH)), int)
    ix = tab["item"], tab["arm"]
    assert len(tab["item"]) == ret.size
    ret[ix] = tab[col]
    return ret


def train(d, draws=100, budget=128, passing=True):
    click = outcomes(d, "click")
    final = outcomes(d, "final")
    gt = click == d.correct
    x = features(d)
    q = onehot(d.qmenu.argmax(-1))
    gold = onehot(d.correct)
    trainset = dict(
        person=onehot(click),
        full=onehot(final),
        qwen_soft=d.qmenu,
        qwen_hard=q,
        keyed=gold,
        unaided=template(d, 1),
        offer10=template(d, 10),
        offer100=template(d, 100),
    )
    passes = grade_mask(d.inside, d.truth[:, None])
    picks = []
    fitted = {}
    rng = np.random.default_rng(55123)
    for rep in range(draws):
        i = rng.choice(d.n, budget, replace=False)
        j = rng.integers(len(WIDTH), size=budget)
        yes = gt[i, j]
        f = x[i, j]
        menu = d.inside[i, j]
        scores = {k: fit_category(f, menu, v[i, j]) for k, v in trainset.items()}
        scores["grade"] = fit_grade(f, menu, d.truth[i], yes)
        scores["naive_pass"] = fit_category(f[yes], menu[yes], gold[i, j][yes])
        if passing:
            scores["accepted"] = fit_passed(x, passes, (i * len(WIDTH) + j)[yes])
        picks.append(dict(kept=int(yes.sum()), wrong_hint=int((~d.cover[i, 0]).sum())))
        for key, v in scores.items():
            fitted.setdefault(key, []).append(v)
    return {k: np.stack(v) for k, v in fitted.items()}, picks
