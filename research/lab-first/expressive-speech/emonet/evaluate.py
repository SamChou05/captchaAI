"""Train on short generated voice performances, test against held-out experts and clips."""

import json, itertools
import numpy as np
from scipy.linalg import solve
from scipy.special import comb
from study import fit, interval

B = 2000
DRAWS = 64


def freq(ratings):
    n = (ratings >= 0).sum(1)
    return (ratings[:, :, None] == [0, 1, 2]).sum(1) / np.maximum(n[:, None], 1)


def normalize(vals, tr):
    return (vals - vals[tr].mean(0)) / np.maximum(vals[tr].std(0), 1e-8)


def historical(d):
    length = len(d["human"])
    label = np.r_[d["label"], d["long_label"]]
    cats = (label[:, None] == np.unique(label)).astype(float)
    raw = np.r_[d["specialist"], d["long_specialist"]]
    r = d["long_human"][:, d["donor"]]
    eligible = (r >= 0).sum(1) > 0
    ix = np.flatnonzero(eligible) + length
    val = normalize(raw, ix)
    X = np.column_stack([cats, val, val[:, None] * cats])
    X -= X[ix].mean(0)
    x = X[ix]
    y = freq(r)[eligible]
    u = y.mean(0)
    beta = solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ (y - u), assume_a="pos")
    probs = (X[:length] @ beta + u).clip(0, 1)
    return probs / probs.sum(1, keepdims=True)


def partition(d):
    labels = d["label"]
    folds = np.full(len(labels), -1)
    rng = np.random.default_rng(811)
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        for j in rng.permutation(ids):
            if folds[j] >= 0:
                continue
            cnt = np.bincount(folds[ids] + 1, minlength=4)[1:]
            k = cnt.argmin()
            folds[d["stem"] == d["stem"][j]] = k
    return folds


def select(d, maxsec):
    a = d["human"]
    voters = d["donor"]
    ix = np.flatnonzero(
        ((a[:, voters] >= 0).sum(1) > 0)
        & ((a[:, ~voters] >= 0).sum(1) > 0)
        & (d["duration"] <= maxsec)
    )
    return {
        k: (v if k.startswith("long_") or k == "donor" else v[ix]) for k, v in d.items()
    }


def signals(d):
    target = historical(d)
    p = {k: d[k] for k in ["gemma", "qwen"]}
    p["history"] = target
    p["ensemble"] = np.mean(list(p.values()), 0)
    return p


def get_kernels(d, p):
    X = d["features"].astype(float)
    X /= np.linalg.norm(X, axis=-1, keepdims=True)
    audio = X @ X.T
    same = np.equal.outer(d["label"], d["label"])
    acoustic = (audio + (1.0 + audio) * same) / 2
    out = dict(voice=acoustic)
    Z = np.column_stack(
        [p["gemma"], p["qwen"], p["history"], d["specialist"] / 2, d["duration"] / 3]
    )
    out["joint"] = acoustic + Z @ Z.T / 3
    return out


def estimate(d, budget=128):
    s = d["human"][:, d["donor"]]
    distribution = freq(s)
    truth = distribution @ [0, 1, 2]
    raw = signals(d)
    K = get_kernels(d, raw)
    fold = partition(d)
    predictions = {k: (pp @ [0, 1, 2])[None] for k, pp in raw.items()}
    predictions["specialist"] = d["specialist"][None]
    predictions["random"] = np.zeros_like(truth)[None]
    predictions["all_donors"] = truth[None]
    predictions["duration"] = d["duration"][None]
    teacher = dict(raw)
    res = {}
    base_probs = np.zeros_like(distribution)
    base = np.zeros_like(truth)
    rng = np.random.default_rng(932)
    for f in np.unique(fold):
        tr = np.flatnonzero(fold != f)
        te = np.flatnonzero(fold == f)
        q = fit(K["joint"], tr, te, distribution[tr])
        base_probs[te] = q
        base[te] = q @ [0, 1, 2]
        for rep in range(DRAWS):
            ix = rng.choice(tr, min(budget, len(tr)), replace=False)
            grade = (rng.random((len(ix), 1)) > distribution[ix].cumsum(1)).sum(1)
            arms = {
                "single": grade,
                "presence": (grade > 0).astype(float),
                "strong": (grade == 2).astype(float),
                "all": truth[ix],
                "specialist": d["specialist"][ix],
            }
            arms.update({n: pred[ix] @ [0, 1, 2] for n, pred in teacher.items()})
            y = np.column_stack(list(arms.values()))
            for name, k in K.items():
                pred = fit(k, ix, te, y)
                for j, n in enumerate(arms):
                    key = name + "/" + n
                    if key not in res:
                        res[key] = np.zeros((DRAWS, len(fold)))
                    res[key][rep, te] = pred[:, j]
    predictions["prior"] = base[None]
    raw["prior"] = base_probs
    return dict(predictions, **res), raw, fold


def pairs(d, fold):
    rows = []
    for style in np.unique(d["label"]):
        for f in np.unique(fold):
            ids = np.flatnonzero((d["label"] == style) & (fold == f))
            rows.extend(itertools.combinations(ids, 2))
    return np.array(rows)


def selection(x):
    return (x > 0) + 0.5 * (x == 0)


def decisions(d, pred, g):
    left, right = g.T
    take = {k: selection(v[:, left] - v[:, right]).mean(0) for k, v in pred.items()}
    s = d["human"][:, d["donor"]]
    raw = freq(s)
    # Fixed 25% blend with a new, independent same-item rating.
    a, b = pred["prior"][0, g.T]
    e = np.arange(3)
    x = 0.75 * a[:, None] + 0.25 * e
    y = 0.75 * b[:, None] + 0.25 * e
    take["review_one"] = 0.5 * (
        (selection(x - b[:, None]) * raw[left]).sum(-1)
        + (selection(a[:, None] - y) * raw[right]).sum(-1)
    )
    take["review_each"] = (
        selection(x[:, :, None] - y[:, None, :])
        * raw[left, :, None]
        * raw[right, None, :]
    ).sum((1, 2))
    return take


def grade_weights(d):
    expert = d["human"][:, ~d["donor"]]
    class_names, style = np.unique(d["label"], return_inverse=True)
    rng = np.random.default_rng(5430)
    viewer = np.vstack(
        [np.ones(expert.shape[1]), rng.exponential(size=(B, expert.shape[1]))]
    )
    rating = (viewer @ np.maximum(expert, 0).T) / (viewer @ (expert >= 0).T)
    n = len(class_names)
    sw = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=B)])
    return rating, sw, style


def report(d, take, g):
    y, sw, style = grade_weights(d)
    left, right = g.T
    count = np.bincount(style[left], minlength=sw.shape[1])
    normalizer = sw[:, count > 0].sum(1)
    wt = (y * sw[:, style]) / normalizer[:, None]
    rows = []
    titles = []
    for k, w in take.items():
        w1 = np.zeros(len(d["case"]))
        np.add.at(w1, left, w / count[style[left]])
        np.add.at(w1, right, (1 - w) / count[style[left]])
        rows.append(w1)
        titles.append(k)
    values = wt @ np.array(rows).T
    sc = dict(zip(titles, values.T))
    main = sc["joint/single"]
    return dict(
        items=len(d["case"]),
        styles=int((count > 0).sum()),
        pairs=len(g),
        score={k: v[0] for k, v in sc.items()},
        gain={k: interval(main - v) for k, v in sc.items()},
        review={
            k: interval(sc[k] - sc["prior"]) for k in ["review_one", "review_each"]
        },
    )


def verification(d, raw):
    r = d["human"]
    a = r[:, d["donor"]]
    b = r[:, ~d["donor"]]
    counts = (a[:, :, None] == [0, 1, 2]).sum(1)
    truth = freq(b)
    out = {}
    for name, transform in [
        ("exact", np.eye(3)),
        ("broad", np.array([[1, 0], [0, 1], [0, 1]])),
        ("strong", np.array([[1, 0], [1, 0], [0, 1]])),
    ]:
        obs = counts @ transform
        fy = truth @ transform
        for k in [1, 2]:
            key = comb(obs, k) / np.maximum(comb(obs.sum(1, keepdims=True), k), 1)
            total = key.sum()
            if total == 0:
                continue
            res = dict(
                coverage=total / len(a),
                human=(key * fy).sum() / total,
                constant=key.sum(0).max() / total,
            )
            for label, p in raw.items():
                pred = (p @ transform).argmax(1)
                res[label] = key[np.arange(len(key)), pred].sum() / total
            out[f"{name}{k}"] = res
    return out


def run(d, secs):
    d = select(d, secs)
    preds, raw, fold = estimate(d)
    g = pairs(d, fold)
    take = decisions(d, preds, g)
    result = report(d, take, g)
    result["verification"] = verification(d, raw)
    return result


if __name__ == "__main__":
    d = dict(np.load("short.npz"))
    r = {"short3": run(d, 3), "short2": run(d, 2)}
    d["donor"] = ~d["donor"]
    r["reverse"] = run(d, 3)
    print(json.dumps(r, indent=2, allow_nan=False))
