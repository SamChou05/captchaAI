"""Content-disjoint cross-fitting of automatic whole-image risk and conditional risk."""

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import features


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500))


def trees():
    return HistGradientBoostingClassifier(
        max_iter=55,
        max_leaf_nodes=4,
        learning_rate=0.075,
        l2_regularization=3,
        min_samples_leaf=12,
        early_stopping=False,
        random_state=407,
    )


def predict(model, x, y, tr, te, width):
    result = np.zeros((te.sum(), width))
    labels = np.unique(y[tr])
    if len(labels) == 1:
        result[:, int(labels[0])] = 1.0
    else:
        model.fit(x[tr], y[tr])
        result[:, model.classes_.astype(int)] = model.predict_proba(x[te])
    return result


def mixture(ps, y):
    target = np.eye(ps.shape[2])[y]
    mat = ps.transpose(1, 0, 2).reshape(ps.shape[1], -1)
    diff = mat - target.reshape(1, -1)
    h = diff @ diff.T / len(y)
    size = len(mat)
    init = np.ones(size) / size
    res = minimize(
        lambda w: w @ h @ w,
        init,
        jac=lambda w: 2 * h @ w,
        bounds=[(0, 1)] * size,
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(size)}
        ],
        method="SLSQP",
        tol=1e-11,
    )
    assert res.success
    return res.x


def nested(fold, y, base):
    out = {}
    weights = {}
    for outer in range(4):
        te = fold == outer
        tr = ~te
        chunk = base(tr, te)
        ps = np.stack(list(chunk.values()), axis=1)
        inner = np.zeros((len(y), *ps.shape[1:]))
        for other in range(4):
            if other == outer:
                continue
            val = fold == other
            sub = base(tr & ~val, val)
            inner[val] = np.stack(list(sub.values()), axis=1)
        ws = mixture(inner[tr], y[tr].astype(int))
        weights[outer] = dict(zip(chunk, ws.tolist()))
        chunk["stack"] = np.einsum("ijc,j->ic", ps, ws)
        for name, values in chunk.items():
            if name not in out:
                out[name] = np.zeros((len(fold), values.shape[1]))
            out[name][te] = values
    return out, weights


def joint(d, blind=False, enrich=None):
    pic, crop = features(d, blind)
    images = [("logistic", logistic, pic), ("trees", trees, pic)]
    crops = [("independent", logistic, crop)]
    if enrich is not None:
        img_feat, glyph_feat = enrich
        im = np.column_stack([pic, img_feat])
        gl = np.column_stack([crop, glyph_feat])
        images.extend([("rich_logistic", logistic, im), ("rich_trees", trees, im)])
        crops.extend(
            [("rich_crop_logistic", logistic, gl), ("rich_crop_trees", trees, gl)]
        )

    def fit(tr, te):
        assert not set(d["group"][tr]) & set(d["group"][te])
        blocks = {}
        for label, model, pic in images:
            blocks[label] = predict(model(), pic, d["state"], tr, te, 3)
            # Factorization gives an independently fitted direct binary any-defect model.
            anyrisk = predict(model(), pic, d["defect"], tr, te, 2)[:, 1]
            top_given_any = predict(model(), pic, d["top"], tr & d["defect"], te, 2)[
                :, 1
            ]
            blocks["direct_" + label] = np.column_stack(
                [1 - anyrisk, anyrisk * top_given_any, anyrisk * (1 - top_given_any)]
            )
        owner = d["owner"]
        ix = tr[owner]
        keep = te[owner]
        n = d["n"][te]
        starts = np.r_[0, n.cumsum()[:-1]]
        for name, model, feat in crops:
            ps = predict(model(), feat, d["y"], ix, keep, 2)[:, 1].clip(1e-8, 1 - 1e-8)
            top = ps[starts]
            clean = np.exp(np.add.reduceat(np.log1p(-ps), starts))
            blocks[name] = np.column_stack([clean, top, np.maximum(0, 1 - clean - top)])
        # For singletons, 'other' is impossible.
        for v in blocks.values():
            v[n == 1, 1] += v[n == 1, 2]
            v[n == 1, 2] = 0.0
        return blocks

    return nested(d["fold"], d["state"], fit)


def residual(d, blind=False, reveal=False):
    keep = d["n"] >= 2
    x = features(d, blind)[0][keep]
    if reveal:
        x = np.column_stack([x, d["top"][keep]])
    target = d["other"][keep]

    def fit(tr, te):
        return {
            k: predict(m(), x, target, tr, te, 2)
            for k, m in [("logistic", logistic), ("trees", trees)]
        }

    arms, weights = nested(d["fold"][keep], target, fit)
    return arms["stack"][:, 1]


def cutoff(d):
    values = d["s"][d["starts"]]
    choice = np.zeros(len(values), dtype=bool)
    thresholds = []
    for f in range(4):
        tr = d["fold"] != f
        v = np.unique(values[tr])
        cuts = np.r_[v[0] - 1.0e-7, (v[:-1] + v[1:]) / 2, v[-1] + 1.0e-7, 1.0]
        misses = np.sum((values[tr, None] > cuts) != d["defect"][tr, None], axis=0)
        threshold = cuts[np.lexsort((abs(cuts - 1), misses))[0]]
        thresholds.append(threshold)
        choice[~tr] = values[~tr] > threshold
    return choice, thresholds
