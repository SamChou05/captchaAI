"""Use a fixed-budget ridge model to score the available candidate points."""

from dataclasses import dataclass

import numpy as np

from inputs import index
from teachers import read

DRAWS = 100
VIEWS = [
    "cold_base",
    "cold_region",
    "cold_full",
    "history_base",
    "history_region",
    "history_full",
]


def gaussian(x, point):
    if not np.isfinite(point).all():
        return np.zeros(len(x))
    return np.exp(-np.sum((x - index(point)) ** 2, axis=1) / 50.0)


def choice(mask, scores):
    # Scores have shape (candidates,methods). A row without valid candidates abstains.
    if not np.any(mask):
        return np.full(scores.shape[1], -1)
    return np.where(mask[:, None], scores, -np.inf).argmax(axis=0)


def folds(d, draws):
    trainids = [d.m["id"][i] for i in d.training]
    fold = np.array([d.fold[p] for p in trainids])
    rng = np.random.default_rng(7197)
    select = []
    for test in range(5):
        pool = np.flatnonzero(fold != test)
        select.append(
            np.stack([rng.choice(pool, 128, replace=False) for _ in range(draws)])
        )
    return select


def responses(d, i, models):
    y, x = d.columns(i)
    pt = d.candidates[d.photo(i)]
    t = d.target[i]
    vals = {"mask": t.secondary[y, x], "human_point": gaussian(pt, t.next_xy)}
    for key, source in models.items():
        loc, conf = source[int(i)]
        likelihood = gaussian(pt, loc)
        vals[key] = likelihood
        vals[key + "_privileged"] = likelihood * t.secondary.any()
        vals[key + "_confidence"] = likelihood * (conf > 0)
    return vals


@dataclass
class Model:
    coeff: np.ndarray
    names: list
    draws: int


def fit(d, f, draws=100, supervision=False, query="true", lam=10, views=VIEWS):
    extra = read("train") if supervision else {}
    stats = []
    for i in d.training:
        out = responses(d, i, extra)
        valid = d.valid[i][d.columns(i)]
        z = f.user(i, query)
        y = np.stack(list(out.values()), axis=1).astype("float32")
        if not valid.any():
            z *= 0
        else:
            # Center the candidate features to train a within-review rank score.
            z = z - z[valid].mean(0)
            z *= valid[:, None]
        mass = max(1, valid.sum())
        stats.append((z.T @ z / mass, z.T @ y / mass))
    gram, rhs = map(np.stack, zip(*stats))
    n = gram.shape[1]
    all_folds = []
    for samples in folds(d, draws):
        # Sum the per-photo sufficient statistics without expanding the candidate grid for each draw.
        weight = np.stack([np.bincount(s, minlength=len(d.training)) for s in samples])
        coeff = []
        names = []
        for view in views:
            ix = f.view(view)
            if view in ("cold_full", "history_full") and supervision:
                keep = list(out)
            else:
                keep = ["mask"]
            inxs = [list(out).index(k) for k in keep]
            g = gram[:, ix][:, :, ix]
            r = rhs[:, ix][:, :, inxs]
            a = (weight @ g.reshape(len(weight.T), -1)).reshape(draws, len(ix), len(ix))
            b = (weight @ r.reshape(len(weight.T), -1)).reshape(draws, len(ix), -1)
            diag = np.arange(len(ix))
            # Equivalent to RMS scaling before a ridge penalty of lam.
            a[:, diag, diag] += np.maximum(1e-7, a[:, diag, diag] * lam / 128)
            coef = np.linalg.solve(a, b)
            for j, k in enumerate(keep):
                z = np.zeros((n, draws), dtype="float32")
                z[ix] = coef[:, :, j].T
                coeff.append(z)
                names.append(
                    (view if k == "mask" else view + "_" + k)
                    + ("" if query == "true" else "_train_" + query)
                )
        all_folds.append(np.stack(coeff, axis=1))
    return Model(np.stack(all_folds), names, draws)


def predictions(model, data, f, item, mode="true"):
    k = data.fold[data.m["id"][item]]
    coef = model.coeff[k]
    matrix = f.user(item, mode)
    scores = matrix @ coef.reshape(len(coef), -1)
    return scores.reshape(len(matrix), len(model.names), model.draws)


def measured(d, idx, actions):
    if actions.ndim == 1:
        actions = actions[:, None]
    yy, xx = d.columns(idx)
    valid = actions >= 0
    y = yy[actions]
    x = xx[actions]
    tgt = d.target[idx]
    return np.stack(
        [(valid & mask[y, x]).mean(1) for mask in [tgt.secondary, tgt.strict]], axis=1
    )


def evaluate(d, f, model):
    # Output per review, per selector, per target, averaged over training draws.
    measures = {name: [] for name in ["sam", "paint"]}
    for i in d.eval:
        scores = predictions(model, d, f, i)
        for key, mask in [("sam", d.valid[i]), ("paint", d.priv[i])]:
            pos = choice(mask[d.columns(i)], scores.reshape(len(scores), -1)).reshape(
                len(model.names), model.draws
            )
            measures[key].append(measured(d, i, pos))
    return {
        k: dict(zip(model.names, np.array(v).transpose(1, 0, 2)))
        for k, v in measures.items()
    }


def raw(d, f):
    all_scores = {key: {} for key in ("sam", "paint")}
    for h, i in enumerate(d.eval):
        v = f.user(i)
        b = f.blocks
        column = {
            "external": v[:, 0],
            "saliency": v[:, 1],
            "near": v[:, b["point"][3]],
            "dino": v[:, b["point"][0]],
            "dino_external": v[:, b["point"][1]],
            "history": v[:, b["history"][0]],
            "history_second": v[:, b["history"][1]],
            "history_coobject": v[:, b["hist_region"][0]],
            "history_coexact": v[:, b["hist_point"][0]],
            "history_near": v[:, b["hist_point"][1]],
            "history_group": v[:, b["hist_point"][2]],
        }
        # Tie break machine choices by the external dense map if all proposals are excluded.
        for method, idx in [
            ("codex", [6, 7]),
            ("qwen", [0, 1]),
            ("options", [6, 7, 0, 1, 2, 3, 4, 5]),
        ]:
            vals = v[:, 0].copy()
            vals[idx] = np.arange(len(idx), 0, -1) + 1
            column[method] = vals
        for maskname, mask in [("sam", d.valid[i]), ("paint", d.priv[i])]:
            ok = mask[d.columns(i)]
            # Tiny tie breaker uses the external map so empty-history maps stay usable.
            scores = np.stack(list(column.values()), axis=-1) + 1e-7 * v[:, 0, None]
            actions = choice(ok, scores)
            hits = measured(d, i, actions)
            ys = d.target[i]
            oracle = [np.any((ok) & m[d.columns(i)]) for m in [ys.secondary, ys.strict]]
            rates = {**dict(zip(column, hits)), "oracle": oracle}
            for method, value in rates.items():
                if method not in all_scores[maskname]:
                    all_scores[maskname][method] = np.zeros((len(d.eval), 2))
                all_scores[maskname][method][h] = value
    return all_scores
