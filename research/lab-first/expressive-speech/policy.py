"""Pick a style instruction before synthesizing a new sentence.

Decide by intent which adverb or template to use with the same generator.
Evaluation averages all samples rather than listening to the candidate first.
"""

import json, sys
import numpy as np
from study import (
    pooled,
    requested,
    boot_data,
    teachers,
    choose,
    aggregate,
    interval,
    select,
    SEED,
)


def controls(d):
    order = []
    sent = []
    emotions = []
    for s in np.unique(d["sentence"]):
        for e in np.unique(d["intent"]):
            row = []
            for t in [1, 2]:
                for a in range(4):
                    keep = (
                        (d["sentence"] == s)
                        & (d["intent"] == e)
                        & (d["template"] == t)
                        & (d["degree"] == a)
                    )
                    ix = np.flatnonzero(keep)
                    assert len(ix) == 3
                    row.append(ix)
            order.append(row)
            sent.append(s)
            emotions.append(e)
    return np.array(order), np.array(sent), np.array(emotions)


def smooth(values):
    """Shared and emotion-specific template, degree and interaction effects, fixed ridge."""
    e, t, a = np.indices((4, 2, 4)).reshape(3, -1)
    cols = [np.equal.outer(x, x).astype(float) for x in [e, t, a]]
    K = (np.ones((32, 32)) + cols[0]) * (1 + cols[1]) * (1 + cols[2]) / 8
    return np.linalg.solve(K + np.eye(32), K) @ values


def choice_weights(s, kind):
    # s shape (draws,emotion,template×degree)
    if kind == "both":
        return choose(s)
    by_template = s.reshape(s.shape[0], 4, 2, 4)
    return (choose(by_template) / 2).reshape(s.shape)


def train(d, kind, draws=128):
    p, _ = pooled(d)
    truth = requested(p, d)
    ts = {k: requested(v, d) for k, v in teachers(d).items()}
    if "vc_scores" in d:
        ts["voiceclap"] = requested(d["vc_scores"], d)
    gs, s, e = controls(d)
    rng = np.random.default_rng(SEED)
    all0 = {}

    def record(name, vals, ix):
        if name not in all0:
            all0[name] = np.zeros((len(s), 8))
        all0[name][ix] = choice_weights(vals, kind).mean(0)

    for sent in np.unique(s):
        test = np.flatnonzero(s == sent)
        train = np.stack(
            [
                gs[(s != sent) & (e == k)].transpose(1, 0, 2).reshape(8, -1)
                for k in range(4)
            ]
        )
        # 32 cells times four distinct clips, one vote each, total 128.
        order = rng.random((draws, *train.shape)).argsort(-1)[..., :4]
        ix = np.take_along_axis(train[None], order, axis=-1)
        yy = {"human128": (rng.random(ix.shape) < truth[ix]).mean(-1)}
        for k, z in ts.items():
            yy[k + "128"] = z[ix].mean(-1)
        yy["human_all"] = truth[train].mean(-1)[None]
        for k, z in ts.items():
            yy[k + "_all"] = z[train].mean(-1)[None]
        yy["blend128"] = (yy["human128"] + yy["ensemble_all"]) / 2
        for key, v in yy.items():
            pp = smooth(v.reshape(-1, 32).T).T.reshape(-1, 4, 8)
            record(key, pp, test)
            record(key + "_raw", v, test)
        shape = (1, 4, 8)
        record("random", np.zeros(shape), test)
        fixed = np.zeros(shape)
        fixed[..., 3] = 1
        if kind == "degree":
            fixed[..., 7] = 1
        record("fixed_extreme", fixed, test)
        fixed = np.zeros(shape)
        fixed[..., 1] = 1
        if kind == "degree":
            fixed[..., 5] = 1
        record("fixed_plain", fixed, test)
    gi = gs.reshape(len(gs), -1)
    out = {k: np.repeat(v / 3, 3, axis=1) for k, v in all0.items()}
    return gi, out


def study(d):
    rate, freq = boot_data(d)
    vals = d["intensity"]
    # Unclear=0, so every valid voter remains in the denominator for strong endorsement.
    intensity = (vals >= 4).sum(1) / (vals >= 0).sum(1)
    ans = {}
    for condition in ["both", "degree"]:
        g, methods = train(d, condition)
        q = {}
        for k, w in methods.items():
            q[k] = aggregate(rate, freq, g, w)
        ctrl = {
            k: interval(q["human128"] - v)
            for k, v in q.items()
            if not k.endswith("_raw")
        }
        ans[condition] = dict(
            availability=g.shape,
            category={k: float(z[0]) for k, z in q.items()},
            vs=ctrl,
            target_intense={
                k: float((w * intensity[g]).sum(1).mean()) for k, w in methods.items()
            },
        )
    return ans


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    v = {m: study(select(d, d["model"] == m)) for m in np.unique(d["model"])}
    print(json.dumps(v, indent=2, allow_nan=False))
