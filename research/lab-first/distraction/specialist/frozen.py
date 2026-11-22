"""Cross-fitted image and region models using masks from admissible source photos only."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from rank import points, splits

ROOT = Path("..")


def allowed(name, ids):
    source = set(ids)
    if name == "unselected":
        source = set(json.loads((ROOT / name / "audit.json").read_text())["source"])
        assert len(source) == 205
    train = json.loads((ROOT / "map.json").read_text())
    test = json.loads((ROOT / name / "map.json").read_text())
    assert {train[k] for k in source}.isdisjoint(test.values())
    return np.array([k in source for k in ids])


def responses(ids, roles):
    d = dict(np.load(ROOT / "marks.npz"))
    options = dict(np.load(ROOT / "options.npz"))
    index = dict(zip(options["ids"], points(options["points"][:, 6])))
    ys = []
    spatial = []
    for name in ids:
        ix = (d["id"] == name) & np.isin(d["panel"], roles)
        val = d["mask"][ix].mean(axis=0)
        ys.append([val.ravel()[index[name]], np.isnan(d["x"][ix]).mean()])
        spatial.append(val.reshape(24, 4, 24, 4).mean((1, 3)).ravel())
    return np.asarray(ys), np.asarray(spatial)


def kernel(views):
    v = views.astype(float)
    v /= np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)
    K = [x @ x.T for x in np.moveaxis(v, 1, 0)]
    return (sum(K) + K[0] * K[2]) / 5


def krr(K, y, tr, te):
    x = K[np.ix_(tr, tr)]
    t = K[np.ix_(te, tr)]
    col = x.mean(axis=0)
    xt = x - col[None, :] - col[:, None] + x.mean()
    score = t - col[None, :] - t.mean(axis=1, keepdims=True) + x.mean()
    coef = np.linalg.solve(xt + np.eye(len(tr)), y[tr] - y[tr].mean(axis=0))
    return score @ coef + y[tr].mean(axis=0)


def dense(patch, where, y, tr, te):
    # Equal sample weight per source photo and per patch. Standardize only on fit photos.
    n = patch.shape[-1]
    X = patch[tr].reshape(-1, n).astype(np.float32)
    target = y[tr].reshape(-1).astype(np.float32)
    mean = X.mean(axis=0)
    ymean = target.mean()
    X -= mean
    gram = X.T @ X
    penalty = np.diag(gram).clip(0.001) * 0.1
    b = np.linalg.solve(gram + np.diag(penalty), X.T @ (target - ymean))
    assigned = (patch[te].astype(np.float32) - mean) @ b + ymean
    local = np.einsum("nsp,np->ns", where[te], assigned)
    return np.column_stack([local, assigned.max(axis=1), assigned.mean(axis=1)])


def build(name):
    a = np.load("source_vision.npz")
    old = allowed(name, a["ids"])
    b = np.load(name + "_vision.npz")
    data = {k: np.concatenate([a[k][old], b[k]]) for k in a}
    cuts = splits(a["ids"][old])
    nold = len(cuts)
    ids = data["ids"]
    assert len(set(ids)) == len(ids)
    K = kernel(data["views"])
    source = np.arange(nold)
    splits_list = [(source, np.arange(nold, len(ids)))]
    for fold in range(5):
        splits_list.append((source[cuts != fold], source[cuts == fold]))
    role_sets = [(1, 2, 3)]
    if name == "confirm":
        role_sets += list(combinations((1, 2, 3), 2))
    v = {"ids": ids, "fold": cuts, "geometry": data["geometry"]}
    for roles in role_sets:
        labels, paint = responses(ids[:nold], roles)
        out = np.full((len(ids), 6), np.nan)
        for tr, te in splits_list:
            assert not set(tr) & set(te)
            out[te, :2] = krr(K, labels, tr, te)
            out[te, 2:] = dense(data["patches"], data["location"], paint, tr, te)
        assert np.isfinite(out).all()
        v["role" + "".join(map(str, roles))] = out
    np.savez_compressed(name + "_scores.npz", **v)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        build(name)
