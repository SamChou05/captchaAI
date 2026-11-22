"""Predict which single spot a new person would mark, using donor data on other photos."""

import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import HistGradientBoostingRegressor


def points(x):
    ints = np.clip(np.nan_to_num(x) * 96, 0, 95).astype(int)
    return np.where(np.isfinite(x).all(-1), ints[..., 1] * 96 + ints[..., 0], -1)


def xy(p):
    return np.column_stack([p % 96, p // 96])


def splits(ids):
    key = lambda i: hashlib.sha256(("photo-review-79" + i).encode()).hexdigest()
    fs = {v: i % 5 for i, v in enumerate(sorted(ids, key=key))}
    return np.array([fs[k] for k in ids])


def files(history):
    d = dict(np.load("marks.npz"))
    a = dict(np.load("options.npz"))
    v = dict(np.load("dense.npz"))
    s = dict(np.load("segments.npz"))
    ids = a["ids"]
    assert np.array_equal(s["ids"], ids) and np.array_equal(v["ids"], ids)
    ps = points(a["points"])
    cf = points(np.column_stack([d["x"], d["y"]]))
    mask = d["mask"].reshape(-1, 96**2)
    attrs = v["features"].reshape(len(ids), 576, -1).astype(np.float32)
    coords = np.arange(2, 96, 4)
    grid = (coords[:, None] * 96 + coords[None, :]).ravel()
    out = []
    for j, uid in enumerate(ids):
        keep = d["id"] == uid
        panels = [np.flatnonzero(keep & (d["panel"] == p)) for p in range(4)]
        assert all(len(k) for k in panels)
        target = mask[panels[1]].mean(0)
        avg = mask[panels[0]].mean(0).reshape(96, 96)
        blur = gaussian_filter(avg, 1.5)
        peak = blur.argmax()
        anchors = ps[j]
        proposal = np.r_[anchors, grid]
        if history:
            proposal = np.r_[proposal, peak]
        actors = panels[2]
        # Append all reviewers' exact points for storage only. The base model cannot use them.
        index = np.r_[proposal, np.maximum(cf[actors], 0)]
        x0, y0 = xy(index).T
        features = [attrs[j, (y0 // 4) * 24 + (x0 // 4)]]
        distances = np.linalg.norm(xy(index)[:, None] - xy(anchors)[None], axis=-1)
        features.append(distances)
        surfaces = s["auto"][j].reshape(len(anchors), -1)
        features.append(surfaces[:, index].T)
        features.append(s["subject"][j].ravel()[index])
        features.append(np.full(len(index), a["confidence"][j]))
        for box in [a["subject"][j], *a["boxes"][j]]:
            l, t, r, b = box * 96
            features.append((x0 >= l) & (x0 <= r) & (y0 >= t) & (y0 <= b))
        if history:
            features.extend(
                [
                    avg.ravel()[index],
                    blur.ravel()[index],
                    gaussian_filter(avg, 5).ravel()[index],
                ]
            )
        X = np.column_stack(features).astype("float32")
        human_segments = s["user"][actors].reshape(len(actors), -1)
        out.append(
            dict(
                id=uid,
                X=X,
                index=index,
                n=len(proposal),
                trial=actors,
                panel=panels,
                points=cf[actors],
                human=human_segments[:, index],
                target=target[index],
                standing=peak,
            )
        )
    return ids, splits(ids), out, d


def view(entry, j, idx):
    n = entry["n"]
    ix = np.r_[idx, n + j]
    p = entry["index"][ix]
    location = entry["points"][j]
    assert location >= 0
    dist = np.linalg.norm(xy(p) - xy(np.array([location])), axis=-1)
    sam = entry["human"][j, ix]
    return np.column_stack([entry["X"][ix], dist, sam]).astype(np.float32), ix


def model():
    return HistGradientBoostingRegressor(
        max_iter=80,
        max_leaf_nodes=12,
        min_samples_leaf=80,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=322,
    )


def run(history=False):
    ids, fold, table, d = files(history)
    n = len(ids)
    sel = np.zeros(n, int)
    surface = np.zeros((n, 24, 24), np.float32)
    prior = np.array([e["standing"] for e in table])
    trial = np.flatnonzero(d["panel"] == 2)
    reviews = {k: np.zeros(len(d["id"]), int) for k in ["added", "fixed", "raw"]}
    rng = np.random.default_rng(730)
    # Use the same sampled candidate cells for each arm.
    trainix = {}
    for i, e in enumerate(table):
        grid = np.arange(8, 8 + 576)
        trainix[i] = np.r_[
            np.arange(8),
            rng.choice(grid, 96, replace=False),
            np.arange(8 + 576, e["n"]),
        ]
    for f in range(5):
        tr = np.flatnonzero(fold != f)
        te = np.flatnonzero(fold == f)
        x = np.vstack([table[i]["X"][trainix[i]] for i in tr])
        y = np.hstack([table[i]["target"][trainix[i]] for i in tr])
        m = model().fit(x, y)
        X = np.stack([table[i]["X"][: table[i]["n"]] for i in te])
        z = m.predict(X.reshape(-1, X.shape[-1])).reshape(len(X), -1)
        for t, p in zip(te, z):
            sel[t] = table[t]["index"][p.argmax()]
            surface[t] = p[8 : 8 + 576].reshape(24, 24)
    suffix = "_standing" if history else ""
    np.savez_compressed(
        "automatic_late" + suffix + ".npz",
        ids=ids,
        surface=surface,
        points=sel,
        initial=prior,
        fold=fold,
    )
    print("base ready", history, flush=True)
    for f in range(5):
        tr = np.flatnonzero(fold != f)
        te = np.flatnonzero(fold == f)
        xs = []
        ys = []
        for i in tr:
            e = table[i]
            valid = np.flatnonzero(e["points"] >= 0)
            if not len(valid):
                continue
            for j in rng.choice(valid, 2, replace=len(valid) < 2):
                x, ix = view(e, j, trainix[i])
                xs.append(x)
                ys.append(e["target"][ix])
        m = model().fit(np.vstack(xs), np.hstack(ys))
        for i in te:
            e = table[i]
            valid = np.flatnonzero(e["points"] >= 0)
            n = e["n"]
            for arr in reviews.values():
                arr[e["trial"]] = sel[i]
            if not len(valid):
                continue
            x = np.stack([view(e, j, np.arange(n))[0] for j in valid])
            scores = m.predict(x.reshape(-1, x.shape[-1])).reshape(len(x), n + 1)
            for j, p in zip(valid, scores):
                ii = e["trial"][j]
                r = p.argmax()
                reviews["fixed"][ii] = e["index"][p[:-1].argmax()]
                reviews["added"][ii] = e["index"][r] if r < n else e["points"][j]
                reviews["raw"][ii] = e["points"][j]
    np.savez_compressed(
        "decision" + suffix + ".npz",
        review_indices=trial,
        **{k: v[trial] for k, v in reviews.items()},
    )


if __name__ == "__main__":
    run()
    run(True)
