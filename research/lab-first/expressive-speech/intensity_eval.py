"""Evaluate one perceived strength label per synthesized utterance."""

import json, sys
import numpy as np
from scipy.stats import binom
from study import (
    panels,
    norm,
    fit,
    choose,
    aggregate,
    interval,
    conditions,
    SEED,
    NBOOT,
)
from review import fresh_weights


def votes(d):
    return [norm((v[..., None] == np.arange(6)).sum(1)) for v in panels(d)]


def priors(d):
    raw = {k: d[k] for k in ["gemma", "qwen"] if k in d}
    # Turn the category specialist's probability into a coarse intensity proxy.
    # Monotone in category probability for ranking strong deliveries.
    same = d["emotion2vec"][np.arange(len(d["intent"])), d["intent"]]
    z = binom.pmf(np.arange(5)[None, :], 4, same[:, None])
    raw["category_proxy"] = np.column_stack([z, np.zeros(len(z))])
    if "vc_scores" in d:
        a = d["vc_scores"][np.arange(len(d["intent"])), d["intent"]]
        z = binom.pmf(np.arange(5)[None, :], 4, np.clip(a[:, None] / 4, 0, 1))
        raw["voiceclap_proxy"] = np.column_stack([z, np.zeros(len(z))])
    raw["ensemble"] = np.mean(list(raw.values()), axis=0)
    return raw


def kers(d, raw):
    raw = {k: v for k, v in raw.items() if k != "ensemble"}
    emb = d["features"].astype(float)
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
    key = d["intent"]
    shared = (1 + np.equal.outer(key, key)) / 2
    audio = emb @ emb.T
    if "vc_features" in d:
        vc = d["vc_features"].astype(float)
        vc /= np.linalg.norm(vc, axis=-1, keepdims=True)
        audio = (audio + vc @ vc.T) / 2
    values = np.column_stack(list(raw.values()))
    K = audio * shared + values @ values.T / len(raw)
    requested = np.eye(5)[d["degree"]]
    meta = K + np.equal.outer(key, key) + requested @ requested.T
    return {"audio": K, "request": meta}


def solve_predictions(d):
    y, _ = votes(d)
    terms = priors(d)
    K = kers(d, terms)
    fixed = np.eye(6)[d["degree"]]
    Y = {"pool": y, "intended": fixed, **terms}
    out = {k: v[None] for k, v in terms.items()}
    out["parameter"] = fixed[None]
    out["random"] = np.full_like(y, 0.166667)[None]
    repetitions = 32
    labels = ["single", *Y]
    for m in K:
        for t in labels:
            out[m + "/" + t] = np.empty((repetitions, len(y), 6))
    base = np.empty_like(y)
    inners = {}
    rng = np.random.default_rng(SEED)
    fold = d["sentence"]
    for s in np.unique(fold):
        te = np.flatnonzero(fold == s)
        tr = np.flatnonzero(fold != s)
        base[te] = norm(fit(K["request"], tr, te, y[tr]))
        inner = np.zeros_like(y)
        for v in np.unique(fold[tr]):
            ii = np.flatnonzero((fold != s) & (fold != v))
            jj = np.flatnonzero(fold == v)
            inner[jj] = norm(fit(K["request"], ii, jj, y[ii]))
        inners[s] = inner
        for rep in range(repetitions):
            sample = rng.choice(tr, 128, replace=False)
            one = np.eye(6)[(rng.random((128, 1)) > y[sample].cumsum(1)).sum(1)]
            responses = np.column_stack([one] + [z[sample] for z in Y.values()])
            for space, k in K.items():
                pred = norm(
                    fit(k, sample, te, responses).reshape(len(te), len(labels), 6)
                )
                for j, t in enumerate(labels):
                    out[space + "/" + t][rep, te] = pred[:, j]
    out["history"] = base[None]
    return out, inners


def measures(d, kind):
    # All endpoints are binary events for one listener's report.
    cls = np.arange(6)[None]
    intended = d["degree"][:, None]
    if kind == "desired":
        return cls == intended
    if kind == "strong":
        return np.broadcast_to((cls >= 3) & (cls < 5), (len(intended), 6))
    if kind == "near":
        return (np.abs(cls - intended) <= 1) & (cls < 5)
    raise ValueError(kind)


def rates(d, marks):
    _, v = panels(d)
    ok = v >= 0
    truth = marks[np.arange(len(v))[:, None], v] * ok
    rng = np.random.default_rng(103)
    users = np.vstack([np.ones(v.shape[1]), rng.exponential(size=(NBOOT, v.shape[1]))])
    target = (users @ truth.T) / (users @ ok.T)
    sentences, groups = np.unique(d["sentence"], return_inverse=True)
    n = len(sentences)
    mass = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), NBOOT)])
    return target, mass[:, groups]


def refresh(d, marks, gs, inners):
    p, _ = votes(d)
    q = (p * marks).sum(1)
    donors = panels(d)[0]
    n = (donors >= 0).sum(1)
    v = q * (1 - q) * n / np.maximum(n - 1, 1)
    for s in np.unique(d["sentence"]):
        # Single observed responses cannot estimate within-clip variance.
        ix = (n == 1) & (d["sentence"] == s)
        v[ix] = np.mean(v[~(n == 1) & (d["sentence"] == s)])
    w = np.zeros(len(q))
    for s, p0 in inners.items():
        hold = s == d["sentence"]
        ix = gs[~hold[gs[:, 0]]]
        residual = q - (p0 * marks).sum(1)
        signal = max(
            0, residual[ix].var(axis=1, ddof=1).mean() - (v[ix] / n[ix]).mean()
        )
        w[hold] = signal / (signal + v[ix].mean() + 1e-10)
    return w, q


def selection(d, pred, inners, kind, group):
    marks = measures(d, kind)
    gs = conditions(d, group)
    real, wt = rates(d, marks)
    predscore = {k: np.sum(p * marks[None], axis=-1) for k, p in pred.items()}
    weights = {k: choose(x[:, gs]).mean(0) for k, x in predscore.items()}
    weights["fixed_extreme"] = choose(d["degree"][gs])
    weights["fixed_first"] = choose(-d["sample"][gs])
    w, q = refresh(d, marks, gs, inners)
    weights["all_donors"] = choose(q[gs])
    weights["review1"], weights["revieweach"] = fresh_weights(
        predscore["history"][0, gs], q[gs], w[gs]
    )
    values = {}
    for k, chosen in weights.items():
        values[k] = aggregate(real, wt, gs, chosen)
    delta = {
        label: interval(values[label + "/single"] - values[label + "/ensemble"])
        for label in ["audio", "request"]
    }
    ref = values["history"]
    for a in ["review1", "revieweach", "all_donors"]:
        delta[a] = interval(values[a] - ref)
    return dict(
        n=len(gs), utility={k: float(r[0]) for k, r in values.items()}, change=delta
    )


def key_metrics(d, pred):
    from scipy.special import comb

    a, b = panels(d)
    obs = (a[..., None] == np.arange(6)).sum(1)
    truth = votes(d)[1]
    ans = {}
    for n in (2, 3):
        kp = comb(obs, n) / np.maximum(comb(obs.sum(1, keepdims=True), n), 1)
        kp[:, 5] = 0
        mat = (np.abs(np.subtract.outer(np.arange(6), np.arange(6))) <= 1).astype(float)
        mat[:, 5] = 0
        for name, tolerance in [("exact", np.eye(6)), ("near", mat)]:
            prob = kp @ tolerance
            denom = kp.sum()
            status = dict(coverage=denom / len(a), human=(prob * truth).sum() / denom)
            for model, score in pred.items():
                if score.shape[0] != 1 or model == "parameter":
                    continue
                item = (score[0] @ tolerance.T).argmax(1)
                status[model] = prob[np.arange(len(a)), item].sum() / denom
            ans[f"{n}_{name}"] = status
    return ans


def run(d):
    preds, inn = solve_predictions(d)
    out = {}
    for kind, g in [("desired", "sample"), ("near", "sample"), ("strong", "degree")]:
        out[kind] = selection(d, preds, inn, kind, g)
    out["verification"] = key_metrics(d, preds)
    return out


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    print(json.dumps(run(d), indent=2, allow_nan=False))
