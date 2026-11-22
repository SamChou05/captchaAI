"""Does one category judgment improve synthetic delivery selection on new sentences?"""

from collections import defaultdict
import json, sys
import numpy as np
from scipy.linalg import solve

SEED = 68291
DRAWS = 32
K = 7
NBOOT = 2000


def counts(a):
    return (a[..., None] == np.arange(K)).sum(1)


def norm(x):
    x = np.maximum(x, 0)
    return x / np.maximum(x.sum(-1, keepdims=True), 1e-12)


def requested(p, d):
    return p[..., np.arange(len(d["intent"])), d["intent"]]


def select(d, indices):
    return {k: v if k == "donors" else v[indices] for k, v in d.items()}


def panels(d):
    v = d["votes"]
    tr = d["donors"]
    return v[:, tr], v[:, ~tr]


def pooled(d):
    a, b = panels(d)
    return norm(counts(a)), norm(counts(b))


def teachers(d):
    m = {k: d[k].astype(float) for k in ["emotion2vec", "gemma", "qwen"] if k in d}
    m["ensemble"] = np.mean(list(m.values()), 0)
    return m


def kernels(d):
    m = teachers(d)
    m.pop("ensemble")
    vec = d["features"].astype(np.float32)
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
    hidden = (vec @ vec.T).astype(float)
    if "vc_features" in d:
        vc = d["vc_features"].astype(float)
        vc /= np.linalg.norm(vc, axis=-1, keepdims=True)
        hidden = (hidden + vc @ vc.T) / 2
    raw = np.column_stack(list(m.values()))
    audio = hidden + (raw @ raw.T) / len(m)
    intent = d["intent"]
    conditional = np.equal.outer(intent, intent)
    ps = np.stack([requested(v, d) for v in m.values()], axis=1)
    intensity = d["degree"] / 3
    goal = (1 + audio + np.outer(intensity, intensity)) * conditional + ps @ ps.T / len(
        m
    )
    return dict(audio=audio, goal=goal, hidden=hidden)


def fit(k, tr, te, targets):
    Ktrain = k[np.ix_(tr, tr)]
    mean = Ktrain.mean(0)
    offset = mean.mean()
    Ktrain = Ktrain - mean[None] - mean[:, None] + offset
    Ktest = k[np.ix_(te, tr)]
    Ktest = Ktest - Ktest.mean(1, keepdims=True) - mean[None] + offset
    z = targets.mean(0)
    out = solve(
        Ktrain + np.eye(len(tr)), targets - z, assume_a="pos", check_finite=False
    )
    return Ktest @ out + z


def conditions(d, name):
    dims = {
        "sample": ["model", "sentence", "intent", "degree", "template"],
        "degree": ["model", "sentence", "intent", "sample", "template"],
    }[name]
    clusters = defaultdict(list)
    for i, keys in enumerate(zip(*(d[x] for x in dims))):
        clusters[keys].append(i)
    return np.array(list(clusters.values()))


def choose(s):
    hit = s == s.max(-1, keepdims=True)
    return hit / hit.sum(-1, keepdims=True)


def assess(d, p):
    _, target = pooled(d)
    pred = p.argmax(-1)
    exact = target[np.arange(len(target)), pred].mean()
    brier = (1 + (p * p - 2 * p * target).sum(-1)).mean()
    return [float(exact), float(brier)]


def solve_study(d, budget=128, draws=DRAWS, model=None):
    k = kernels(d)
    panel, target = pooled(d)
    raw = teachers(d)
    labelsets = {"pooled": panel, "intended": np.eye(K)[d["intent"]], **raw}
    metrics = {}
    outputs = {}
    seven = {}
    hold = (d["model"] == model) if model is not None else np.ones(len(panel), bool)
    check = select(d, hold)
    for name, p in {**raw, "neutral": np.tile(np.eye(K)[4], (len(panel), 1))}.items():
        seven[name] = p[None, hold]
    names = ["single", *labelsets.keys()]
    for space in k:
        if space != "goal":
            for label in names:
                seven[f"{space}/{label}"] = np.empty((draws, len(panel), K))
        else:
            for label in names:
                outputs[f"{space}/{label}"] = np.empty((draws, len(panel)))
    rng = np.random.default_rng(SEED)
    for sentence in sorted(set(d["sentence"])):
        te = np.flatnonzero(hold & (d["sentence"] == sentence))
        other = (d["model"] != model) if model is not None else hold
        pool = np.flatnonzero(other & (d["sentence"] != sentence))
        for rep in range(draws):
            tr = rng.choice(pool, budget, replace=False)
            observed = (rng.random((len(tr), 1)) > panel[tr].cumsum(1)).sum(1)
            Y = np.stack(
                [np.eye(K)[observed]] + [q[tr] for q in labelsets.values()], axis=1
            )
            for space, ker in k.items():
                if space == "goal":
                    hit = Y[np.arange(len(tr)), :, d["intent"][tr]]
                    scores = fit(ker, tr, te, hit)
                    for pos, label in enumerate(names):
                        outputs[f"{space}/{label}"][rep, te] = scores[:, pos]
                else:
                    values = fit(ker, tr, te, Y.reshape(len(tr), -1)).reshape(
                        len(te), len(names), K
                    )
                    for pos, label in enumerate(names):
                        seven[f"{space}/{label}"][rep, te] = norm(values[:, pos])
    for key in outputs:
        outputs[key] = outputs[key][:, hold]
    for key, pp in seven.items():
        if pp.shape[1] == len(panel):
            pp = pp[:, hold]
        outputs[key] = requested(pp, check)
        metrics[key] = assess(check, pp)
    if "vc_scores" in d:
        outputs["voiceclap"] = requested(d["vc_scores"], d)[None, hold]
    rate = requested(target, d)[hold]
    outputs["random"] = np.zeros(rate.shape)[None]
    outputs["fixed_first"] = -d["sample"][hold][None].astype(float)
    outputs["fixed_extreme"] = d["degree"][hold][None].astype(float)
    return check, outputs, metrics


def boot_data(d):
    _, v = panels(d)
    truth = v == d["intent"][:, None]
    rng = np.random.default_rng(103)
    users = np.vstack([np.ones(v.shape[1]), rng.exponential(size=(NBOOT, v.shape[1]))])
    rates = (users @ truth.T) / (users @ (v != -1).T)
    sentences, groups = np.unique(d["sentence"], return_inverse=True)
    n = len(sentences)
    sen = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), NBOOT)])
    return rates, sen[:, groups]


def interval(score):
    return [float(score[0]), *np.quantile(score[1:], [0.025, 0.975]).tolist()]


def aggregate(rates, freq, gs, weights):
    item = np.zeros(rates.shape[1])
    item[gs.ravel()] = weights.ravel()
    score = (rates * freq) @ item
    total = freq[:, gs[:, 0]].sum(1)
    return score / total


def summary(d, outputs, metrics):
    rates, frequency = boot_data(d)
    res = {"prediction_match_brier": metrics, "selection": {}}
    for task in ["sample", "degree"]:
        g = conditions(d, task)
        choices = {}
        for name, p in outputs.items():
            weights = choose(p[:, g]).mean(0)
            choices[name] = aggregate(rates, frequency, g, weights)
        base = "audio/single"
        ctrl = [
            k
            for k in choices
            if "/" not in k
            or k
            in [
                "audio/ensemble",
                "audio/pooled",
                "audio/intended",
                "goal/single",
                "hidden/single",
            ]
        ]
        res["selection"][task] = dict(
            groups=len(g),
            rates={k: float(v[0]) for k, v in choices.items()},
            single_minus={k: interval(choices[base] - choices[k]) for k in ctrl},
            matched={
                k: interval(choices[f"{k}/single"] - choices[f"{k}/ensemble"])
                for k in ["audio", "goal", "hidden"]
            },
        )
    return res


def analyze(d, model=None):
    clip, outputs, meas = solve_study(d, model=model)
    return summary(clip, outputs, meas)


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    r = {}
    for model in np.unique(d["model"]):
        r[model] = analyze(select(d, d["model"] == model))
    if len(r) > 1:
        r["other_generators_to_gpt"] = analyze(d, "gpt-4o-mini-tts")
    print(json.dumps(r, indent=2, allow_nan=False))
