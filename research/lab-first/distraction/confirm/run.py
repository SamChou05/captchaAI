"""Frozen later cohort: one proposed removal, a trained scorer, and a possible new tap."""

from pathlib import Path
from itertools import permutations
import json, sys
import numpy as np
from sklearn.linear_model import Ridge
from rank import xy, points

DRAWS = 64
BOOT = 1000
VERSIONS = dict(base=[], active=[0], point=[0, 1, 2], bit=[3], paint=[0, 3])


def tables(root, confirm):
    opt = dict(np.load(root / "options.npz"))
    sam = np.load(root / "segments.npz")["auto"].reshape(len(opt["ids"]), -1, 96 * 96)
    d = dict(np.load(root / "marks.npz"))
    mask = d["mask"].reshape(len(d["id"]), -1)
    tap = points(np.column_stack([d["x"], d["y"]]))
    prior = {
        r["id"]: r["codex1"][:2]
        for r in map(json.loads, (root / "qwen_review.jsonl").open())
    }
    slot = 0 if confirm else 6
    results = []
    for j, name in enumerate(opt["ids"]):
        p = points(opt["points"][j, slot])
        segment = sam[j, slot]
        markers = {}
        for key in range(6):
            ix = np.flatnonzero((d["panel"] == key) & (d["id"] == name))
            u = tap[ix]
            score = np.exp(
                -np.square(xy(u) - xy(np.array([p]))).sum(1) / (2 * 7.0**2)
            ) * (u >= 0)
            on = segment[u] * (u >= 0)
            val = np.column_stack([u < 0, score, on, mask[ix, p]])
            markers[key] = {"workers": d["worker"][ix], "features": val}
        conf = int(opt["confidence"][j])
        x = [int(conf == 2), int(conf == 0), *prior[name]]
        direct = opt["expected"][j] if confirm else [0.0, 0.0]
        results.append(dict(id=name, panel=markers, x=x, direct=direct, conf=conf))
    return results


def source(items, role):
    return np.stack(
        [row["panel"][role]["features"][:, [3, 0]].mean(0) for row in items]
    )


def pick(items, roles, n, k):
    rng = np.random.default_rng(411)
    out = []
    for row in items:
        vals = np.concatenate([row["panel"][r]["features"] for r in roles])
        assert len(vals) >= k
        ii = rng.random((n, len(vals))).argsort(1)[:, :k]
        out.append(vals[ii].mean(1))
    return np.stack(out, 1)


def format_input(items, reviews, keys, standing):
    out = np.array([r["x"] for r in items])
    if standing:
        out = np.column_stack([out, source(items, 0)])
    vals = reviews[:, :, keys]
    feats = np.broadcast_to(out[None], (len(vals), *out.shape))
    return np.concatenate([feats, vals], -1)


def model(X, Y, Xtest):
    x = X.reshape(-1, X.shape[-1])
    std = x.std(0).clip(1e-5)
    m = Ridge(alpha=16 * len(X)).fit(x / std, np.tile(Y, (len(X), 1)))
    p = m.predict(Xtest.reshape(-1, X.shape[-1]) / std)
    return p.reshape(len(Xtest), Xtest.shape[1], 2)


def predict(old, new, standing, test):
    if test in (1, 2, 3):
        review = sorted({1, 2, 3} - {test})
        pairs = list(permutations(review, 2))
    else:
        review = [9 - test]
        pairs = list(permutations((1, 2, 3), 2))
    direct = np.array([r["direct"] for r in new])[None]
    base = np.array([r["x"] for r in new])[None]
    pred = {
        "confidence": np.stack([base[:, :, 0], 1 - base[:, :, 0]], -1),
        "codex": direct,
        "qwen": base[:, :, 2:4],
    }
    if standing:
        pred["counts"] = source(new, 0)[None]
    for cost in (1, 3):
        signal = pick(new, review, DRAWS, cost)
        obs = {r: pick(old, [r], 16, cost) for _, r in pairs}
        for name, keys in VERSIONS.items():
            if name == "base" and cost > 1:
                continue
            key = name if name == "base" else f"{name}{cost}"
            test_signals = signal if keys else signal[:1]
            Xtest = format_input(new, test_signals, keys, standing)
            models = []
            for prior, rev in pairs:
                labels = source(old, prior)
                X = format_input(old, obs[rev], keys, standing)
                models.append(model(X, labels, Xtest))
            pred[key] = np.mean(models, 0)
            pred["blend_" + key] = (pred[key] + direct) / 2
    return pred


def bootstrap(new, nboot):
    people = (
        max(
            w
            for row in new
            for panel in row["panel"].values()
            for w in panel["workers"]
        )
        + 1
    )
    n = len(new)
    rng = np.random.default_rng(4265)
    users = np.vstack([np.ones(people), rng.exponential(size=(nboot, people))])
    photos = np.vstack(
        [np.ones(n), rng.multinomial(n, np.full(n, 1 / n), nboot)]
    ).astype("int16")
    return users, photos


def targets(new, panel, userweight):
    out = []
    for r in new:
        crew = r["panel"][panel]
        w = userweight[:, crew["workers"]]
        w = w / w.sum(1, keepdims=True)
        out.append(w @ crew["features"][:, [3, 0]])
    return np.stack(out, 1)


def score(pred, truth, weight):
    v = pred[:, :, 0]
    # Item score order determines top-half selection; rerank each cluster draw.
    ix = np.argsort(-v, axis=1)
    vs = np.take_along_axis(v, ix, axis=1)
    tied = np.any(vs[:, :-1] == vs[:, 1:])
    result = np.zeros(len(weight))
    size = len(vs[0]) * 0.5
    for start in range(0, len(weight), 16):
        w = weight[start : start + 16, ix]
        m = w.cumsum(-1, dtype="int16")
        if tied:
            cutoff = np.argmax(m >= size, axis=-1, keepdims=True)
            key = np.take_along_axis(vs[None], cutoff, axis=-1)
            above = vs[None] > key
            same = vs[None] == key
            frac = (size - (above * w).sum(-1)) / (same * w).sum(-1)
            accepted = w * (above + frac[..., None] * same)
        else:
            accepted = np.minimum(w, np.maximum(0, size - (m - w)))
        t = truth[start : start + len(w), :, 0][:, ix]
        result[start : start + len(w)] = (accepted * t).sum(-1).mean(1) / size
    keep = (pred[:, :, 0] >= pred[:, :, 1]).mean(0)
    choice = truth[:, :, 0] * keep + truth[:, :, 1] * (1 - keep)
    second = (choice * weight).mean(1)
    return np.stack([result, second], axis=-1)


def method(old, new, standing, testpanels, nboot):
    output = {}
    user, ms = bootstrap(new, nboot)
    for t in testpanels:
        y = targets(new, t, user)
        preds = predict(old, new, standing, t)
        for key, v in preds.items():
            s = score(v, y, ms)
            if key not in output:
                output[key] = s.copy()
            else:
                output[key] += s
    scores = {k: v / len(testpanels) for k, v in output.items()}
    result = {"scores": {k: v[0].tolist() for k, v in scores.items()}}
    compare = {}
    for kind in ["point1", "point3", "bit1", "bit3"]:
        for mix in ("", "blend_"):
            name = mix + kind
            controls = [
                "base",
                "codex",
                "qwen",
                "confidence",
                "blend_base",
                mix + "active" + kind[-1],
                mix + "point" + kind[-1],
            ]
            if standing:
                controls += ["counts"]
            comp = {}
            for k in controls:
                a = scores[name] - scores[k]
                if len(a) > 1:
                    comp[k] = np.vstack(
                        [a[0], np.quantile(a[1:], [0.025, 0.975], axis=0)]
                    ).T.tolist()
            compare[name] = comp
    result["difference"] = compare
    return result


def run(nboot):
    old = tables(Path(".."), False)
    new = tables(Path("."), True)
    high = [row for row in new if len(row["panel"][0]["workers"])]
    low = [row for row in new if len(row["panel"][4]["workers"])]
    assert len(high) == len(low) == 80
    out = dict(metrics=["top_half_hit", "offer_versus_keep"])
    for name, items, standing, panels in [
        ("screened", high, False, [1, 2, 3]),
        ("standing", high, True, [1, 2, 3]),
        ("initial_only", low, False, [4, 5]),
    ]:
        out[name] = method(old, items, standing, panels, nboot)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(int(sys.argv[1]))
