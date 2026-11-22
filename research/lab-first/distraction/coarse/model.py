"""Predict crowd-supported regions using only the unmarked test photo."""

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PIXELS, D, admissible, coordinates, folds, panels


def predictors(visual, points, subject):
    n = visual.shape[0]
    y, x = (np.indices((n, n)) + 0.5) / n
    q = np.stack([x, y], -1)
    features = [visual, np.linalg.norm(q[:, :, None] - points, axis=-1)]
    start, end = subject[:2], subject[2:]
    features.append(((q >= start) & (q <= end)).all(-1, keepdims=True))
    features.append(np.linalg.norm(q - (start + end) / 2, axis=-1, keepdims=True))
    return np.concatenate(features, axis=-1).reshape(n * n, -1)


def fit(root):
    source = panels(root / "marks.npz")
    ids = sorted(source)
    split = folds(ids)
    visual = dict(np.load(root / "dense.npz"))
    options = dict(np.load(root / "options.npz"))
    vi = {v: i for i, v in enumerate(visual["ids"])}
    oi = {v: i for i, v in enumerate(options["ids"])}
    n = visual["features"].shape[1]
    mult = D // n
    xx = []
    yy = []
    loc = []
    for uid in ids:
        features = visual["features"][vi[uid]]
        pts = options["points"][oi[uid]]
        box = options["subject"][oi[uid]]
        xx.append(predictors(features, pts, box))
        key = admissible(source[uid][0], 2)[:PIXELS]
        yy.append(key.reshape(n, mult, n, mult).mean(axis=(1, 3)))
        loc.append(coordinates(pts))
    X = np.asarray(xx, dtype=np.float32)
    yy = np.array(yy)
    groups = np.array([split[i] for i in ids])
    result = np.empty((len(ids), n, n), dtype=np.float32)
    model = HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=15,
        l2_regularization=2,
        min_samples_leaf=80,
        early_stopping=False,
        random_state=42,
    )
    for f in range(5):
        te = groups == f
        model.fit(X[~te].reshape(-1, X.shape[-1]), yy[~te].flatten())
        result[te] = model.predict(X[te].reshape(-1, X.shape[-1])).reshape(-1, n, n)
    best = result.reshape(len(ids), -1).argmax(axis=1)
    points = coordinates(np.column_stack([best % n + 0.5, best // n + 0.5]) / n)
    return {
        "ids": ids,
        "names": [*list(options["names"]), "learned"],
        "points": np.column_stack([loc, points]),
        "surface": result,
    }


if __name__ == "__main__":
    np.savez_compressed("automatic.npz", **fit(Path(sys.argv[1])))
