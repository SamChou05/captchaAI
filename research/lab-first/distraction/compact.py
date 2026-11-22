"""Decision-specific small-model robustness after the high-dimensional initial study."""

import json, itertools
import numpy as np
from sklearn.linear_model import Ridge
from rank import points, xy, splits
from evaluate import interval
from offer import rank

DRAWS = 128


def read():
    opt = dict(np.load("options.npz"))
    d = dict(np.load("marks.npz"))
    timing = dict(np.load("timing.npz"))
    selected = timing["selected"] & ~timing["returning"]
    for k in ("worker", "seconds", "position"):
        assert np.array_equal(timing[k][selected], d[k])
    d["empty_assignment"] = timing["empty_assignment"][selected]
    seg = np.load("segments.npz")["auto"].reshape(256, 8, -1)
    src = {q["id"]: q for q in map(json.loads, open("qwen_review.jsonl"))}
    x = []
    qwen = []
    features = np.zeros((len(d["id"]), 7))
    target = np.zeros((len(d["id"]), 3))
    panel = [[], [], [], []]
    ids = opt["ids"]
    engine = points(opt["points"])
    human = points(np.column_stack([d["x"], d["y"]]))
    mask = d["mask"].reshape(len(d["id"]), -1)
    for j, k in enumerate(ids):
        ix = np.flatnonzero(d["id"] == k)
        for r in range(4):
            panel[r].append(ix[d["panel"][ix] == r])
        a, b = engine[j, 6:8]
        q = src[k]
        qwen.append(
            [q["codex1"][0], (q["codex1"][1] + q["codex2"][1]) / 2, q["codex2"][0]]
        )
        t = np.column_stack([mask[ix, a], human[ix] < 0, mask[ix, b]])
        target[ix] = t
        u = human[ix]
        mix = []
        for c, p in [(6, a), (7, b)]:
            sim = np.exp(-np.square(xy(u) - xy(np.array([p]))).sum(1) / (2 * 7.0**2))
            same = seg[j, c, u]
            mix.extend([sim * (u >= 0), same * (u >= 0)])
        features[ix] = np.column_stack([u < 0, *mix, t[:, 0], t[:, 2]])
        confidence = opt["confidence"][j]
        x.append([confidence == 2, confidence == 0, *qwen[-1]])
    return d, ids, splits(ids), np.array(x), np.array(qwen), panel, features, target


def estimate(fold, base, extra, target):
    rep, n, _ = extra.shape
    x0 = np.broadcast_to(base[None], (rep, n, base.shape[1]))
    X = np.concatenate([x0, extra], axis=2)
    outputs = np.zeros((rep, n, 3))
    for f in range(5):
        tr = fold != f
        te = ~tr
        xx = X[:16, tr].reshape(-1, X.shape[2])
        epochs = min(rep, 16)
        yy = np.tile(target[tr], (epochs, 1))
        std = np.maximum(xx.std(0), 1e-4)
        m = Ridge(alpha=16 * epochs).fit(xx / std, yy)
        vals = m.predict(X[:, te].reshape(-1, X.shape[2]) / std)
        outputs[:, te] = vals.reshape(rep, te.sum(), 3)
    return outputs


def learned_points():
    sel = np.load("point-proxy/points.npz")
    row = sel["row"]
    u = points(np.stack([sel["x"], sel["y"]], -1))
    opt = dict(np.load("options.npz"))
    engine = points(opt["points"])
    segments = np.load("segments.npz")["auto"].reshape(256, 8, -1)
    result = {}
    for r, uid, pts in zip(row, sel["id"], u):
        j = np.flatnonzero(opt["ids"] == uid)[0]
        obj = []
        for idx in (6, 7):
            v = engine[j, idx]
            score = np.exp(
                -np.square(xy(pts) - xy(np.array([v]))).sum(1) / (2 * 7.0**2)
            )
            obj.extend([score * (pts >= 0), segments[j, idx, pts] * (pts >= 0)])
        result[r] = np.column_stack(obj)
    return result


def draw(choices, features, amount, sim=None):
    rng = np.random.default_rng(8192)
    out = []
    for ix in choices:
        n = len(ix)
        candidates = ix[rng.random((DRAWS, n)).argsort(1)[:, :amount]]
        assert n >= amount
        batch = features[candidates].copy()
        if sim is not None:
            keys = rng.integers(32, size=candidates.size)
            loc = np.stack([sim[a][b] for a, b in zip(candidates.ravel(), keys)])
            batch[:, :, 1:5] = loc.reshape(DRAWS, amount, 4)
        out.append(batch.mean(1))
    return np.stack(out, axis=1)


def compare(data, photo, engaged, roles, sim=None):
    d, ids, fold, X, qwen, panels, features, target = data
    prior, review, evalpanel = [panels[i] for i in roles]
    early = panels[0]
    if engaged:
        pick = lambda inds: [ix[~d["empty_assignment"][ix]] for ix in inds]
        prior, review, evalpanel, early = map(pick, (prior, review, evalpanel, early))
    # For a matched 3-observation arm, keep photos with 3+ options in every panel.
    keep = np.array(
        [
            j
            for j in range(len(ids))
            if min(len(prior[j]), len(review[j]), len(evalpanel[j])) >= 3
            and len(early[j]) > 0
        ]
    )
    fold = fold[keep]
    n = len(keep)
    expected = lambda sel: np.stack([target[sel[j]].mean(0) for j in keep])
    xs = X[keep]
    init = expected(early)
    if photo == "early":
        xs = np.column_stack([xs, init])
    shots = [review[j] for j in keep]
    ev = expected(evalpanel)
    y = expected(prior)
    direct = np.zeros((1, n, 3))
    direct[0, :, 0] = X[keep, 0]
    direct[0, :, 1] = 1.0 - direct[0, :, 0]
    out = dict(confident=direct, qwen=qwen[None, keep], direct_early=init[None])
    nope = np.zeros((1, n, 0))
    out["confidence_trained"] = estimate(fold, xs[:, :2], nope, y)
    out["original"] = estimate(fold, xs, nope, y)
    for k in (1, 3):
        obs = draw(shots, features, k, sim)
        for kind, ix in [
            ("active", [0]),
            ("point", [0, 1, 2, 3, 4]),
            ("paint", [0, 5, 6]),
        ]:
            out[kind + str(k)] = estimate(fold, xs, obs[:, :, ix], y)
    res = {}
    for name, p in out.items():
        recommend = (p[:, :, 0] >= p[:, :, 1]).mean(0)
        alt = (p[:, :, 0] >= p[:, :, 2]).mean(0)
        this = rank(fold, p[:, :, 0]).mean(0)
        res[name] = dict(
            offer=(ev[:, 0] * recommend + ev[:, 1] * (1 - recommend), np.ones(n)),
            rerank=(ev[:, 0] * alt + ev[:, 2] * (1 - alt), np.ones(n)),
            half=(ev[:, 0] * this, this),
        )
    return keep, res


def summarize(allcases):
    rng = np.random.default_rng(143)
    n = len(allcases[0][0])
    first = allcases[0][1]
    for ix, _ in allcases:
        assert np.array_equal(ix, allcases[0][0])
    W = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), 2000)])
    vals = {}
    for name, metrics in first.items():
        vals[name] = {}
        for m in metrics:
            a = np.array([res[name][m] for _, res in allcases])
            vals[name][m] = (W @ a[:, 0, :].mean(0)) / (W @ a[:, 1, :].mean(0))
    rpt = dict(
        photos=n, rates={k: {n: a[0] for n, a in v.items()} for k, v in vals.items()}
    )
    for k in ["point1", "point3", "paint3"]:
        rpt[k] = {}
        for c in [
            "original",
            "confident",
            "confidence_trained",
            "active" + k[-1],
            "direct_early",
            "qwen",
        ]:
            rpt[k][c] = {m: interval(v - vals[c][m]) for m, v in vals[k].items()}
    return rpt


def main():
    data = read()
    sim = learned_points()
    report = {}
    for mode in ("photo", "early"):
        allcases = [
            compare(data, mode, False, roles)
            for roles in itertools.permutations((1, 2, 3))
        ]
        report[mode] = summarize(allcases[:1])
        report[mode + "_rotated"] = summarize(allcases)
        report[mode + "_engaged"] = summarize(
            [
                compare(data, mode, True, roles)
                for roles in itertools.permutations((1, 2, 3))
            ]
        )
        report[mode + "_simulator"] = summarize(
            [compare(data, mode, False, (1, 2, 3), sim)]
        )
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
