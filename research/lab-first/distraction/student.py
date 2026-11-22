"""Can training with 128 projected taps select better locations on other photos?"""

import numpy as np, json
from rank import files, xy
from evaluate import interval, bootstrap
from scipy.linalg import solve

DRAWS = 32


def gaussian(coords, points):
    diff = xy(coords)[:, None] - xy(points)[None]
    return np.exp(-np.square(diff).sum(-1) / (2 * 5**2))


def build(standalone):
    ids, fold, table, d = files(False)
    rows = []
    seg = dict(np.load("segments.npz"))
    for i, v in enumerate(table):
        options = v["index"][:8]
        act = np.arange(8 if standalone else 0, v["n"])
        loc = v["index"][act]
        X = v["X"][act, : 39 if standalone else v["X"].shape[1]].astype("float64")
        learn = np.flatnonzero(v["points"] >= 0)
        assert len(learn) > 0
        users = v["trial"][learn]
        gauss = gaussian(loc, v["points"][learn])
        actual = d["mask"][users].reshape(len(users), -1)[:, loc].T
        sam = seg["user"][users].reshape(len(users), -1)[:, loc].T
        emitted = {
            "human_point": gauss,
            "human_sam": sam,
            "human_mask": actual,
            "history_mean": v["target"][None, act].T,
        }
        for kind, array in [
            ("point", gaussian(loc, options)),
            ("sam", seg["auto"][i].reshape(8, -1)[:, loc].T),
        ]:
            emitted["codex_" + kind] = array[:, 6, None]
            emitted["qwen_" + kind] = array[:, 0, None]
            emitted["ensemble_" + kind] = array[:, [6, 0, 2]].mean(1, keepdims=True)
        # Explicit intercept in the uncentered normal equations.
        X = np.column_stack([np.ones(len(X)), X])
        gram = (X.T @ X) / len(X)
        rhs = {k: X.T @ v / len(X) for k, v in emitted.items()}
        rows.append(dict(x=X, gram=gram, rhs=rhs, n=len(learn), loc=loc))
    return ids, fold, rows, d


def train(standalone):
    ids, fold, cases, d = build(standalone)
    labels = list(cases[0]["rhs"])
    gram = np.stack([c["gram"] for c in cases])
    rng = np.random.default_rng(555)
    decisions = np.zeros((len(cases), DRAWS, len(labels)), int)
    for f in np.unique(fold):
        te = np.flatnonzero(fold == f)
        order = np.flatnonzero(fold != f)
        xt = np.stack([cases[i]["x"] for i in te])
        coords = np.stack([cases[i]["loc"] for i in te])
        for j in range(DRAWS):
            tr = rng.choice(order, 128, replace=False)
            A = gram[tr].sum(0)
            penalty = np.maximum(1e-8, np.diag(A) / len(tr) - (A[:, 0] / len(tr)) ** 2)
            penalty[0] = 0
            rhs = np.zeros((len(A), len(labels)))
            for ii in tr:
                case = cases[ii]
                idx = rng.integers(case["n"])
                rhs += np.column_stack(
                    [v[:, idx if v.shape[1] > 1 else 0] for v in case["rhs"].values()]
                )
            beta = solve(A + np.diag(penalty), rhs, assume_a="pos")
            pred = (xt.reshape(-1, len(A)) @ beta).reshape(len(te), len(xt[0]), -1)
            decisions[te, j] = np.take_along_axis(coords, pred.argmax(1), axis=1)
    return ids, d, decisions, labels


def summary(ids, d, acts, labels):
    w, pix = bootstrap(d, ids)
    total = np.zeros((len(w), len(labels)))
    scaled = d["mask"].reshape(len(d["id"]), -1)
    for j, uid in enumerate(ids):
        test = np.flatnonzero((d["id"] == uid) & (d["panel"] == 3))
        mass = w[:, d["worker"][test]]
        mass /= mass.sum(1, keepdims=True)
        val = scaled[test][:, acts[j]].mean(1)
        total += (mass @ val) * pix[:, j, None]
    sc = dict(zip(labels, (total / len(ids)).T))
    out = dict(results={k: float(v[0]) for k, v in sc.items()})
    for kind in ["human_point", "human_sam", "human_mask"]:
        out[kind] = {k: interval(sc[kind] - v) for k, v in sc.items()}
    return out


if __name__ == "__main__":
    ans = {k: summary(*train(s)) for k, s in [("full", False), ("standalone", True)]}
    print(json.dumps(ans, indent=2, allow_nan=False))
