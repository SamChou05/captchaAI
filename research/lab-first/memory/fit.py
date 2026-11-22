"""Build image- and student-disjoint predictions of repeat detection.
The selected model is calibrated on AMT responses from other image groups.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.cluster import MiniBatchKMeans


def records(path):
    with open(path) as f:
        yield from csv.DictReader(f)


def inputs():
    report = Path("cat_excluded.txt")
    excluded = set(report.read_text().splitlines()) if report.exists() else set()
    names = []
    emb = []
    score = []
    for p in sorted(Path("cat_scores").glob("*.npz")):
        r = np.load(p)
        for k, x, s in zip(r["path"], r["embedding"], r["score"]):
            if k in excluded:
                continue
            names.append(Path(k).name)
            emb.append(x)
            score.append(s)
    assert len(set(names)) == len(names) == 18000 - len(excluded)
    return np.asarray(names), np.array(emb, dtype=float), np.array(score)


def groups(names, x, filler):
    if filler:
        z = x / np.linalg.norm(x, axis=1)[:, None]
        return MiniBatchKMeans(
            n_clusters=90, batch_size=400, n_init=3, random_state=387
        ).fit_predict(z)
    meta = {r["image_file"]: r["subcategory"] for r in records("memcat_image_data.csv")}
    return np.unique([meta[k] for k in names], return_inverse=True)[1]


def raw(tag):
    names, x, score = inputs()
    available = {r["image_file"] for r in records("memcat_image_data.csv")}
    fill = tag == "vigilance"
    sel = np.array([(nm not in available) == fill for nm in names])
    names, x, score = names[sel], x[sel], score[sel]
    ix = {name: i for i, name in enumerate(names)}
    strata = groups(names, x, fill)
    # Greedily divide clusters to balance the number of images assigned to each fold.
    order = np.argsort(-np.bincount(strata), kind="stable")
    weight = np.zeros(5)
    folds = np.empty(len(order), int)
    for g in order:
        dest = weight.argmin()
        folds[g] = dest
        weight[dest] += sum(strata == g)
    fold = folds[strata]
    limits = [1, 2, 4, 7] if fill else [21, 34, 79, 150]
    length = 8 if fill else 151
    lookup = np.searchsorted(limits, np.arange(length))
    counts = np.zeros((len(names), 2, 4, 3), np.int32)
    rates = np.zeros((length, 3), int)
    for v in records(tag + ".csv"):
        k = ix.get(v["image_file"])
        if k is None:
            continue
        lag = int(float(v["lag"]))
        dat = (1, int(v["hit"]), int(v["false_alarm"]))
        counts[k, int(v["amt"]), lookup[lag]] += dat
        rates[lag] += dat
    if not fill:
        # Larger short bin includes the earliest two lags. Last bin is 80..150.
        counts[:, :, 1] += counts[:, :, 0]
    return {
        "names": names,
        "emb": x,
        "score": score,
        "strata": strata,
        "fold": fold,
        "counts": counts,
        "rates": rates,
    }


def pred(x, v, targets, fold):
    """Train on three folds, choose regression strength and update coefficient on a fourth."""
    shape = targets.shape[:2]
    oo = np.zeros(shape)
    inner = np.zeros(shape)
    scalar = np.zeros(shape)
    methods = []
    for f in range(5):
        te = fold == f
        ca = fold == (f + 1) % 5
        train = ~(ca | te)
        emb = (x - x[train].mean(0)) / (x[train].std(0) + 1e-8) / np.sqrt(x.shape[1])
        value = (v - v[train].mean()) / v[train].std()
        simple = np.column_stack([np.ones(len(x)), value, value**2])
        features = np.column_stack([simple, emb])
        allfit = np.flatnonzero(te | ca)
        cal = ca[allfit]
        test = te[allfit]
        for j in range(4):
            count = targets[:, j, 0]
            y = targets[:, j, 1] / np.maximum(count, 1)
            w = count[train] / count[train].mean()
            z = features[train]
            cov = z.T @ (w[:, None] * z)
            rhs = (z.T * w) @ y[train]
            reg = np.concatenate([[1e-6] * 3, [1] * x.shape[1]])
            raw = features[allfit, :3] @ np.linalg.solve(cov[:3, :3], rhs[:3])
            scalar[te, j] = np.clip(raw[test], 0, 1)
            choices = [raw]
            for penalty in (0.5, 5, 50, 500):
                beta = cho_solve(cho_factor(cov + np.diag(penalty * reg)), rhs)
                choices.append(features[allfit] @ beta)
            p = np.clip(choices, 0, 1)
            err = np.average((p[:, cal] - y[ca]) ** 2, axis=1, weights=count[ca])
            m = err.argmin()
            methods.append(int(m))
            oo[te, j] = p[m, test]
            inner[ca, j] = p[m, cal]
    return oo, inner, scalar, methods


def fit(tag):
    d = raw(tag)
    x = d.pop("emb")
    v = d["score"]
    n = d["counts"][:, 1]
    oo, cal, base, pick = pred(x, v, n, d["fold"])
    # For matching similar pictures, fixed 48-dim random projection of visual descriptors.
    projection = np.random.default_rng(74).normal(size=(x.shape[1], 48))
    feat = x @ projection
    feat = feat / np.linalg.norm(feat, axis=1)[:, None]
    np.savez_compressed(
        tag + ".npz",
        **d,
        match=feat.astype("float16"),
        p=oo,
        pcal=cal,
        scalar=base,
        model_choices=pick,
    )
    print(tag, len(oo), pick, flush=True)


if __name__ == "__main__":
    for tag in ["vigilance", "target"]:
        fit(tag)
