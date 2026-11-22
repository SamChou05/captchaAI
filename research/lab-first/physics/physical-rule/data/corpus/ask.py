"""Exploratory policy to choose a short question likely to expose a violation."""

import numpy as np
from models import column, numeric, ridge, textmatrix
from run import write
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from source import load, pairs


def inputs(rows):
    s = [text for r in rows for text in r["rule"]]
    y = [{"Y": 0, "N": 1, "?": 2}[v] for r in rows for v in r["labels"]]
    return s, np.array(y)


def reader(train, test):
    tr, label = inputs(train)
    te, y = inputs(test)
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    x = tf.fit_transform(tr)
    model = LogisticRegression(C=2, max_iter=300).fit(x, label)
    p = model.predict_proba(tf.transform(te)).reshape(len(test), 3, 3)
    return p, np.eye(3)[y].reshape(len(test), 3, 3)


def main():
    train, test = ([r for r in z if r["strict"]] for z in load())
    p, y = reader(train, test)
    delta = (y - p)[..., 1:]
    n = len(test)
    lengths = np.array([[len(t.split()) for t in r["rule"]] for r in test])
    short = lengths.argmin(1)
    ok = lengths <= 10
    hazard = np.where(ok, p[:, :, 1], -1)
    best = np.where(ok.any(1), hazard.argmax(1), short)
    confidence = hazard.max(1)
    pos = np.arange(n)
    pairscores = {
        "random": delta,
        "shortest": delta[pos, short, None],
        "likely_violation": delta[pos, best, None],
        "all": delta.mean(1, keepdims=True),
    }
    _, x = numeric(test)
    x = np.column_stack([x, p.mean(1), p.max(1), p[pos, best], p[pos, short]])
    t = column(test, "pc")
    pred = {}
    for f in range(5):
        tr = column(test, "fold") != f
        mat = textmatrix(test, tr, x)
        for name, rev in [("automatic", None), *pairscores.items()]:
            sub = ridge(mat, t, tr, rev)
            if name not in pred:
                pred[name] = np.zeros((len(test), sub.shape[1]))
            pred[name][~tr] = sub
    ans = dict(
        n_clips=n,
        any_short=int(np.sum(ok.any(1))),
        auto_rule_accuracy=float(np.mean(y.argmax(2) == p.argmax(2))),
        freq={
            k: arr.mean((0, 1)).tolist()
            for k, arr in [
                ("original", y),
                ("short", y[pos, short, None]),
                ("targeted", y[pos, best, None]),
            ]
        },
    )
    a, b = pairs(test)
    sign = np.sign(t[a] - t[b])

    def score(z):
        return 0.5 + 0.5 * np.sign(z * sign[:, None]).mean(1)

    base = pred.pop("automatic")
    methods = {"automatic": score(base[a] - base[b])}
    for k, v in pred.items():
        A = score(v[a] - base[b])
        B = score(base[a] - v[b])
        methods[k + "_either"] = (A + B) * 0.5
        if k == "likely_violation":
            methods["targeted"] = np.where(
                confidence[a] == confidence[b],
                (A + B) / 2,
                np.where(confidence[a] > confidence[b], A, B),
            )
        m = (v[a, :, None] - v[b, None, :]).reshape(len(a), -1)
        methods[k + "_both"] = score(m)
    for label, use in [
        ("all", np.ones(len(a), bool)),
        ("both_short", ok.any(1)[a] & ok.any(1)[b]),
        ("gap2", abs(t[a] - t[b]) >= 2),
    ]:
        ids = column(test, "group")[a][use]
        group, ix = np.unique(ids, return_inverse=True)
        size = len(group)
        w = np.random.default_rng(1112).multinomial(
            size, np.ones(size) / size, size=5000
        )
        denom = w @ np.bincount(ix)
        out = dict(n=int(use.sum()), prompts=size, accuracy={}, gains={})
        for key, acc in methods.items():
            out["accuracy"][key] = float(acc[use].mean())
            v = (acc - methods["automatic"])[use]
            dist = w @ np.bincount(ix, weights=v) / denom
            out["gains"][key] = [
                float(v.mean()),
                *np.quantile(dist, [0.025, 0.975]).tolist(),
            ]
        ans[label] = out
    write("ask.json", ans)


if __name__ == "__main__":
    main()
