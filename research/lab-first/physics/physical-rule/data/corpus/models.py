"""Prompt-held-out scalar models. Every random-rule profile is enumerated exactly."""

import itertools

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from source import h, pairs


def column(rows, key):
    return np.array([r[key] for r in rows])


def numeric(rows):
    a = column(rows, "pc_pred") - 3
    b = column(rows, "sa_pred") - 3
    onehot = np.eye(len(set(column(rows, "generator"))))[
        np.unique(column(rows, "generator"), return_inverse=True)[1]
    ]
    x = np.column_stack(
        [
            np.eye(5)[(a + 2).astype(int)],
            np.eye(5)[(b + 2).astype(int)],
            a * b,
            onehot,
            onehot * a[:, None],
            onehot * b[:, None],
        ]
    )
    return onehot, x


def review(rows, mode):
    values = []
    for r in rows:
        options = np.arange(len(r["labels"]))
        x = np.column_stack(
            [np.array(r["labels"]) == "N", np.array(r["labels"]) == "?"]
        )
        if mode == "all":
            comb = [options]
        elif mode == "short":
            chosen = min(
                options, key=lambda n: (len(r["rule"][n].split()), h(r["rule"][n]))
            )
            comb = [[chosen]]
        else:
            k = 1 if mode == "one" else 2
            comb = [list(c) for c in itertools.combinations(options, min(k, len(x)))]
        values.append(np.array([x[sub].mean(0) for sub in comb]))
    # Broadcast cases with different counts to least-common-multiple, ensuring
    # equal total weight for each clip regardless of statement count.
    n = int(np.lcm.reduce([len(v) for v in values]))
    return np.stack([np.tile(v, (n // len(v), 1)) for v in values])


def textmatrix(rows, tr, base):
    docs = [" ".join(r["rule"]) for r in rows]
    tf = TfidfVectorizer(
        min_df=3, ngram_range=(1, 2), sublinear_tf=True, max_features=8000
    )
    tf.fit([d for i, d in enumerate(docs) if tr[i]])
    return hstack([base, tf.transform(docs)], format="csr")


def ridge(x, y, tr, extra=None):
    n = len(y)
    count = 1
    if extra is not None:
        count = extra.shape[1]
        at = np.repeat(np.arange(n), count)
        x = hstack([x[at], extra.reshape(n * count, -1)], format="csr")
        tr = tr[at]
        y = y[at]
    model = Ridge(alpha=3.0 * count, solver="lsqr", tol=1e-7)
    model.fit(x[tr], y[tr])
    return model.predict(x[~tr]).reshape(-1, count)


def fit(rows):
    gen, base = numeric(rows)
    profile = {m: review(rows, m) for m in ("one", "two", "all", "short")}
    fold = column(rows, "fold")
    y = column(rows, "pc")
    estimates = {"raw": column(rows, "pc_pred")[:, None]}
    for test in range(5):
        tr = fold != test
        outs = {"generator": ridge(csr_matrix(gen), y, tr)}
        for tag, x in [("cal", csr_matrix(base)), ("text", textmatrix(rows, tr, base))]:
            outs[tag] = ridge(x, y, tr)
            for m, p in profile.items():
                outs[tag + "_" + m] = ridge(x, y, tr, p)
        for name, values in outs.items():
            if name not in estimates:
                estimates[name] = np.zeros((len(rows), values.shape[1]))
            estimates[name][~tr] = values
    return estimates


def pair_logistic(rows):
    # Train directly on same-prompt ranking. A symmetric, zero-intercept logit
    # treats swapping the two clips identically, including a single review.
    a, b = pairs(rows)
    gen, x = numeric(rows)
    labels = column(rows, "pc")
    target = labels[a] > labels[b]
    fold = column(rows, "fold")[a]
    variants = {"rank": np.zeros((len(a), 1, 0))}
    for mode in ["one", "all"]:
        v = review(rows, mode)
        n = v.shape[1]
        # 1 denotes which option was reviewed, to learn a zero point for the cue.
        p = np.concatenate([np.ones((len(rows), n, 1)), v], axis=2)
        variants[f"rank_{mode}_either"] = np.concatenate([p[a], -p[b]], axis=1)
        variants[f"rank_{mode}_both"] = (p[a, :, None, :] - p[b, None, :, :]).reshape(
            len(a), n * n, 3
        )
    results = {}
    for name, feat in variants.items():
        n = feat.shape[1]
        z = np.column_stack(
            [np.repeat(x[a] - x[b], n, axis=0), feat.reshape(len(a) * n, -1)]
        )
        fl = np.repeat(fold, n)
        score = np.zeros(len(z))
        for f in range(5):
            te = fl == f
            model = LogisticRegression(fit_intercept=False, C=0.3 / n, max_iter=400)
            model.fit(z[~te], np.repeat(target, n)[~te])
            score[te] = model.decision_function(z[te])
        results[name] = (
            score.reshape(len(a), n) * (2 * target.astype(float) - 1)[:, None]
        )
    return results
