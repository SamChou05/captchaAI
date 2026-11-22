"""Fixed cross-source ranking evaluation from matched human and automatic video scores."""

from collections import defaultdict
import json
import numpy as np
from scipy.stats import spearmanr


def std(x):
    return (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-7)


def available(data):
    return [k for k in ("codex", "qwen", "phyprobe") if k in data]


def index(d, dataset, source=None):
    valid = d["dataset"] == dataset
    if source is not None:
        valid &= d["source"] == source
    return np.flatnonzero(valid)


def sources(d, ix):
    labels = {}
    y = d["pc"][ix]
    labels["pc"] = std(y)
    labels["binary"] = std((y >= 4).astype(float))
    for k in ["vq", "ta", "tier"] + available(d):
        v = d[k][ix]
        if np.isfinite(v).all() and np.std(v) > 1e-8:
            labels[k] = std(v if k != "tier" else -v)
    auto = available(d)
    if "qwen" in d:
        labels["generalists"] = std((d["qwen"][ix] + d["codex"][ix]) / 2)
    labels["all_teachers"] = std(np.mean([labels[k] for k in auto], axis=0))
    return labels


def kernels(d, training):
    ks = {name: d[name].astype(float) for name in ["dino", "pe"] if name in d}
    base = np.mean(list(ks.values()), axis=0)
    for name, auto in [
        ("joint", [v for v in available(d) if v != "phyprobe"]),
        ("specialist", available(d)),
    ]:
        if name == "specialist" and "phyprobe" not in d:
            continue
        x = np.column_stack([d[k] for k in auto])
        x = (x - x[training].mean(0)) / np.maximum(x[training].std(0), 0.01)
        ks[name] = base + x @ x.T / len(auto)
    return ks


def predict(kernel, groups, responses, alpha=1):
    # An unpenalized intercept per training source captures changes in scale means.
    ix = np.concatenate(groups)
    k = kernel[:, ix].copy()
    lo = 0
    for group in groups:
        cols = slice(lo, lo + len(group))
        k[:, cols] -= k[:, cols].mean(1, keepdims=True)
        lo += len(group)
    tr = k[ix].copy()
    Y = np.array(responses, dtype=float).copy()
    lo = 0
    for group in groups:
        part = slice(lo, lo + len(group))
        tr[part] -= tr[part].mean(0)
        Y[part] -= Y[part].mean(0)
        lo += len(group)
    assert np.allclose(tr, tr.T)
    return k @ np.linalg.solve(tr + alpha * np.eye(len(ix)), Y)


def raw(d, tr):
    auto = available(d)
    methods = {k: d[k] for k in ["official_pc", "published_pc"] + auto}
    if "qwen" in auto:
        methods["generalists"] = (d["qwen"] + d["codex"]) / 2
    scores = [(d[k] - d[k][tr].mean()) / d[k][tr].std() for k in auto]
    methods["all_teachers"] = np.mean(scores, 0)
    return methods


def learned(d, source, base=None):
    targets = sources(d, source)
    Y = np.column_stack(list(targets.values()))
    tr = [source]
    if base is not None:
        tr.insert(0, base)
        ys = std(d["pc"][base])
        Y = np.vstack([np.tile(ys[:, None], (1, Y.shape[1])), Y])
    ans = {}
    for method, k in kernels(d, tr[0]).items():
        p = predict(k, tr, Y)
        ans[method] = dict(zip(targets, p.T))
        if base is not None:
            ans[method]["original"] = predict(k, [base], ys)
    return ans


def pairs(d, ix):
    groups = defaultdict(list)
    for i in ix:
        groups[d["pair"][i]].append(i)
    rows = np.array(list(groups.values()))
    assert rows.shape[1] == 2
    return rows


def selected(scores, target):
    quota = int(np.ceil(0.4 * len(scores)))
    cutoff = np.sort(scores)[-quota]
    higher = scores > cutoff
    return float(
        (
            target[higher].sum()
            + (quota - higher.sum()) * target[scores == cutoff].mean()
        )
        / quota
    )


def stats(rating, score, pairs):
    # Use signed choices with ties resolved by an equal chance of each.
    a, b = pairs.T
    y = rating[a] - rating[b]
    pref = np.sign(score[a] - score[b])
    selected_rate = (rating[a] + rating[b] + pref * y) / 2
    agreement = (1 + np.sign(y) * pref) / 2
    ix = pairs.ravel()
    corr = spearmanr(rating[ix], score[ix]).statistic if np.std(score[ix]) else 0.0
    summary = dict(
        chosen=float(selected_rate.mean()),
        agreement=float(agreement[y != 0].mean()),
        spearman=float(corr),
        curation_good=selected(score[ix], rating[ix] >= 4),
    )
    return summary, selected_rate


def interval(values):
    rng = np.random.default_rng(121)
    n = len(values)
    y = values[rng.integers(n, size=(4000, n))].mean(axis=1)
    return [float(values.mean()), *map(float, np.quantile(y, [0.025, 0.975]))]


def summarize(d, pair, models, compare=True):
    res = {}
    z = {}
    for k, p in models.items():
        if not np.isfinite(p[pair]).all():
            continue
        res[k], z[k] = stats(d["pc"], p, pair)
    out = dict(scores=res)
    if compare:
        out["pc_minus"] = {k: interval(z["pc"] - a) for k, a in z.items() if k != "pc"}
    return out


def run(d):
    vp = index(d, "vp", "train")
    vf = index(d, "vf", "test")
    target_vp = pairs(d, index(d, "vp", "test"))
    target_vf = pairs(d, index(d, "vf"))
    assert (
        len(vp) == len(vf) == 128
        and target_vp.shape == (96, 2)
        and target_vf.shape == (128, 2)
    )

    def short(p):
        a, b = p.T
        return dict(
            pairs=len(p),
            untied=int((d["pc"][a] != d["pc"][b]).sum()),
            random=float(d["pc"][p].mean()),
            oracle=float(d["pc"][p].max(1).mean()),
        )

    out = dict(
        populations={"vp": short(target_vp), "vf": short(target_vf)},
        direct={},
        learned={},
        subsets={},
    )
    for name, p in [("vp", target_vp), ("vf", target_vf)]:
        comp = d if name == "vp" else {k: v for k, v in d.items() if k != "phyprobe"}
        out["direct"][name] = summarize(
            d, p, raw(comp, vf if name == "vp" else vp), False
        )
    operations = [
        ("vf_to_vp", vf, None, target_vp),
        ("vf_added_to_vp", vf, vp, target_vp),
        ("vp_to_vf", vp, None, target_vf),
    ]
    for name, src, base, p in operations:
        used_d = (
            d if name != "vp_to_vf" else {k: v for k, v in d.items() if k != "phyprobe"}
        )
        fits = learned(used_d, src, base)
        rr = {}
        for feat, mm in fits.items():
            rr[feat] = summarize(d, p, mm)
            hs = stats(d["pc"], mm["pc"], p)[1]
            rr[feat]["pc_minus_direct"] = {
                m: interval(hs - stats(d["pc"], r, p)[1])
                for m, r in raw(used_d, src).items()
                if np.isfinite(r[p]).all()
            }
        out["learned"][name] = rr
        masks = {}
        i, j = p.T
        masks["opposite_generalists"] = (d["codex"][i] - d["codex"][j]) * (
            d["qwen"][i] - d["qwen"][j]
        ) < 0
        masks["gap2"] = np.abs(d["pc"][i] - d["pc"][j]) >= 2
        if name == "vp_to_vf":
            masks["same_tier"] = np.equal(*d["tier"][p].T)
        used = d["family"][src] if base is None else d["family"][np.r_[src, base]]
        masks["both_new"] = ~np.isin(d["family"][p], used).any(1)
        for label, mask in masks.items():
            if mask.sum() < 4:
                continue
            cohort = p[mask]
            key = name + "_" + label
            out["subsets"][key] = short(cohort)
            for feat, mm in fits.items():
                out["subsets"][key][feat] = summarize(d, cohort, mm)
    return out


if __name__ == "__main__":
    d = dict(np.load("study.npz"))
    print(json.dumps(run(d), indent=2, allow_nan=False))
