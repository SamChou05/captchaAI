"""Held-out human detection probability and selection. Run from prepared data dir."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

BUDGETS = (1, 3, 8)
BOOT = 2000
SEED = 418
SETTINGS = [
    ("S", "immediate", "key", 2),
    ("S", "immediate", "click", 2),
    ("S", "immediate", "click", 3),
    ("S", "mixed", "key", 2),
    ("S", "mixed", "click", 3),
    ("R", "all", "click", 10),
    ("R", "all", "click", 30),
    ("R", "main", "click", 10),
]


def read(source):
    items = pd.read_json("manifest.json").set_index("item")
    df = items[items.study == source]
    frames = []
    if source == "S":
        for cohort in [1, 2]:
            a = pd.read_csv(f"pilot{cohort}.csv")
            a = a[a.first_image.isin(df.index)].drop_duplicates(
                ["sbj_id", "first_image"]
            )
            # Completion is measured from first image, including imposed onset delay.
            g = pd.DataFrame(
                dict(
                    viewer=a.sbj_id,
                    group=a.cond,
                    ok=a.hit,
                    item=a.first_image,
                    delay=a.change_onset_alt,
                    key=(a.key_time - a.trialStart) / 1000,
                    click=a.trial_dur / 1000,
                    onset=(a.changeOnset - a.trialStart) / 1000,
                    cohort=cohort,
                )
            )
            frames.append(g)
        d = pd.concat(frames)
    else:
        a = pd.read_csv("rmit_trials.csv")
        d = pd.DataFrame(
            dict(
                viewer=a["Participant Private ID"],
                group=a.Set,
                ok=a.Correct.eq(1),
                item=a.Image,
                delay=1,
                click=a["Response Time"] / 1000,
                cohort=a.Version,
            )
        )
    assert not d.duplicated(["viewer", "item"]).any()
    assert d.groupby("viewer").cohort.nunique().max() == 1
    assert d.groupby("viewer").group.nunique().max() == 1
    d["easy"] = d.item.map(df.easy)
    d["code"] = d.item.map(df.code)
    return d


def scope(d, s):
    if s == "immediate":
        return d[d.delay == 1]
    if s == "second":
        return d[d.delay == 2]
    if s == "main":
        return d[~d.easy]
    if s == "easy":
        return d[d.easy]
    return d


def describe(src, d):
    result = {}
    sets = ["all", "immediate", "second"] if src == "S" else ["all", "main", "easy"]
    for sub in sets:
        g = scope(d, sub)
        x = dict(
            trials=len(g),
            participants=g.viewer.nunique(),
            items=g.item.nunique(),
            final_localizations=int(g.ok.sum()),
        )
        for act in ["key", "click"] if src == "S" else ["click"]:
            x[act] = {
                str(t): int(((g[act] <= t) & g.ok).sum()) for t in [1, 2, 3, 5, 10, 30]
            }
            x[act]["median_if_correct"] = float(g.loc[g.ok, act].median())
            m = g.groupby("item").apply(
                lambda h: (h.ok & h[act].le(2)).mean(), include_groups=False
            )
            x[act]["n_items_above_80pct_at_2s"] = int((m >= 0.8).sum())
        result[sub] = x
    return result


def matrices(d, s, a, t, codes):
    g = scope(d, s).copy()
    g["y"] = (g.ok & g[a].le(t)).astype(float)
    arrays = []
    for c in [1, 2]:
        f = g[g.cohort == c]
        mat = f.pivot(index="viewer", columns="code", values="y").reindex(columns=codes)
        groups = f.groupby("viewer").group.first().reindex(mat.index).to_numpy()
        arrays.append((mat.to_numpy(), groups))
    return arrays


def nsplit(n, nfold=5):
    return KFold(n_splits=nfold, shuffle=True, random_state=SEED).split(np.arange(n))


def predict(x, y, x2, limits):
    if not x.shape[-1]:
        return np.full(len(x2), y.mean())
    trans = StandardScaler().fit(x)
    model = RidgeCV(alphas=[0.1, 1, 10, 100, 1000, 10000])
    model.fit(trans.transform(x), y)
    return np.clip(model.predict(trans.transform(x2)), *limits)


def fit(x, means, varnoise, n, contrast=False):
    """Estimate between-item residual variance from inner out-of-sample predictions."""
    lim = (-1, 1) if contrast else (0, 1)
    y = means[:, 0] - means[:, 1] if contrast else means[:, 0]
    pred = np.zeros(len(x))
    folds = np.zeros(len(x))
    prior_weights = np.zeros((len(BUDGETS), len(x)))
    for fold, (train, test) in enumerate(nsplit(len(x))):
        folds[test] = fold
        pred[test] = predict(x[train], y[train], x[test], lim)
        predinner = np.zeros(len(train))
        for ii, jj in nsplit(len(train), 4):
            predinner[jj] = predict(x[train[ii]], y[train[ii]], x[train[jj]], lim)
        v = float(
            np.mean((y[train] - predinner) ** 2 - (varnoise[train] / n[train]).sum(1))
        )
        resid = max(0, v)
        noise = varnoise[train].sum(1).mean()
        for j, k in enumerate(BUDGETS):
            prior_weights[j, test] = resid / max(1e-12, resid + noise / k)
    return pred, prior_weights, folds


def bootmean(y, groups, seed=SEED):
    rng = np.random.default_rng(seed)
    person = np.ones((BOOT + 1, len(y)))
    for g in np.unique(groups):
        loc = groups == g
        n = loc.sum()
        person[1:, loc] = rng.multinomial(n, np.full(n, 1 / n), size=BOOT)
    total = person @ np.isfinite(y)
    assert total.min() > 0
    return (person @ np.nan_to_num(y)) / total


def bootweights(n):
    rng = np.random.default_rng(SEED + 1)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=BOOT)])


def pack(arr):
    lo, hi = np.quantile(arr[1:], [0.025, 0.975])
    return dict(estimate=float(arr[0]), lo=float(lo), hi=float(hi))


def columns(feats):
    return {
        name: feats[[c for c in feats if c.startswith(prefix)]].to_numpy(dtype=float)
        for name, prefix in [
            ("constant", "no_feature"),
            ("pixel", ("geom", "pix")),
            ("saliency", "sal"),
            ("dino", "sem"),
            ("codex", "codex"),
            ("full", ("geom", "pix", "sal", "sem", "codex")),
        ]
    }


def distribution(n, r, k):
    return hypergeom.pmf(np.arange(k + 1)[None, :], n[:, None], r[:, None], k)


def win(x):
    return (x > 0) + 0.5 * (x == 0)


def score(pred, prob, rate, wt, i, j):
    mu = (prob * pred).sum(1)
    moment = (prob * pred * pred).sum(1)
    brier = ((moment + rate * (1 - 2 * mu)) * wt).sum(1) / wt.sum(1)
    # Probability of choosing i over j averages all independent k-tap draws.
    choose = (
        win(pred[i, :, None] - pred[j, None, :]) * prob[i, :, None] * prob[j, None, :]
    ).sum((1, 2))
    utility = rate[:, i] * choose + rate[:, j] * (1 - choose)
    mass = wt[:, i] * wt[:, j]
    return brier, (utility * mass).sum(1) / mass.sum(1)


def test(d, feats, sub, act, t):
    codes = sorted(scope(d, sub).code.unique())
    features = columns(feats.loc[codes])
    ((y, _), (evaluation, groups)) = matrices(d, sub, act, t, codes)
    n = np.isfinite(y).sum(0)
    yes = np.nansum(y, 0)
    means = (yes / n)[:, None]
    noise = np.nanvar(y, axis=0, ddof=1)[:, None]
    rate = bootmean(evaluation, groups)
    wt = bootweights(len(codes))
    all_models = {}
    for model, x in features.items():
        pred, w, folds = fit(x, means, noise, n[:, None])
        i, j = np.where(np.triu(folds[:, None] == folds[None, :], 1))
        arr = score(pred[:, None], np.ones((len(codes), 1)), rate, wt, i, j)
        all_models[model] = dict(brier=float(arr[0][0]), choice=float(arr[1][0]))
    assert model == "full"
    out = dict(
        models=all_models,
        extra={},
        mean_rate=float(rate[0].mean()),
        min_train_per_item=int(n.min()),
        pairs=len(i),
    )
    for ix, k in enumerate(BUDGETS):
        if n.min() < k:
            continue
        p = (1 - w[ix, :, None]) * pred[:, None] + w[ix, :, None] * np.arange(k + 1)[
            None, :
        ] / k
        vals = score(p, distribution(n, yes, k), rate, wt, i, j)
        out["extra"][str(k)] = dict(
            brier=float(vals[0][0]),
            choice=float(vals[1][0]),
            brier_improvement=pack(arr[0] - vals[0]),
            choice_gain=pack(vals[1] - arr[1]),
            mean_weight=float(w[ix].mean()),
        )
    # Keep the exact 1st cohort labels for all scenes OTHER than the held-out scenes.
    # Sparse training budgets use the same draws for all folds; no labels on tested scenes.
    out["sparse_training"] = {}
    rng = np.random.default_rng(SEED)
    for k in (1, 3):
        br, ut = 0.0, 0.0
        for rep in range(32):
            ym = rng.hypergeometric(yes.astype(int), (n - yes).astype(int), k) / k
            p = np.zeros(len(x))
            for tr, te in nsplit(len(x)):
                p[te] = predict(x[tr], ym[tr], x[te], (0, 1))
            b, c = score(p[:, None], np.ones((len(codes), 1)), rate[:1], wt[:1], i, j)
            br += b[0] / 32
            ut += c[0] / 32
        out["sparse_training"][str(k)] = dict(brier=float(br), choice=float(ut))
    return out


def schedule(d, feats, act, t):
    codes = sorted(d.code.unique())
    both = [matrices(d, sub, act, t, codes) for sub in ["immediate", "second"]]
    assert np.array_equal(both[0][1][1], both[1][1][1])
    n = np.stack([np.isfinite(m[0][0]).sum(0) for m in both], axis=-1)
    yes = np.stack([np.nansum(m[0][0], axis=0) for m in both], axis=-1)
    means = yes / n
    noise = np.stack([np.nanvar(m[0][0], axis=0, ddof=1) for m in both], axis=-1)
    rate1, rate2 = [bootmean(*m[1]) for m in both]
    wt = bootweights(len(codes))

    def utility(choose):
        return ((choose * rate1 + (1 - choose) * rate2) * wt).sum(1) / wt.sum(1)

    out = dict(early=float(utility(1)[0]), late=float(utility(0)[0]), extra={})
    x = columns(feats.loc[codes])["full"]
    pred, w, _ = fit(x, means, noise, n, contrast=True)
    base = utility(win(pred))
    out["full"] = float(base[0])
    out["full_minus_early"] = pack(base - utility(1))
    for ix, k in enumerate(BUDGETS):
        if n.min() < k:
            continue
        dif = (np.arange(k + 1)[:, None] - np.arange(k + 1)[None, :]) / k
        ps = (1 - w[ix, :, None, None]) * pred[:, None, None] + w[
            ix, :, None, None
        ] * dif[None]
        pa, pb = [distribution(n[:, j], yes[:, j], k) for j in [0, 1]]
        take = (win(ps) * pa[:, :, None] * pb[:, None, :]).sum((1, 2))
        val = utility(take)
        out["extra"][str(k)] = dict(
            choice=float(val[0]),
            gain=pack(val - base),
            vs_early=pack(val - utility(1)),
            vs_late=pack(val - utility(0)),
            mean_weight=float(w[ix].mean()),
        )
    return out


def main():
    data = {s: read(s) for s in "SR"}
    f = pd.read_json("features.jsonl", lines=True).set_index("code").sort_index()
    assert len(f) == 104
    scores = []
    for source in "SR":
        path = Path("blind") / source / "answers.csv"
        r = pd.read_csv(path, header=None, names=["code", "codex"]).set_index("code")
        assert r.index.is_unique and set(r.index) == set(data[source].code)
        assert r.codex.between(0, 100).all()
        scores.append(r)
    out = dict(codex=["S", "R"], curves={}, verification={}, test={}, schedule={})
    f = f.join(pd.concat(scores), validate="one_to_one")
    for s, d in data.items():
        out["curves"][s] = describe(s, d)
        v = f.loc[sorted(d.code.unique())]
        out["verification"][s] = dict(
            n=len(v), pixel=int(v.pixel_hit.sum()), dino=int(v.dino_hit.sum())
        )
    for s, sub, act, t in SETTINGS:
        key = f"{s}_{sub}_{act}_{t}"
        out["test"][key] = test(data[s], f, sub, act, t)
    for act, t in [("key", 2), ("click", 2), ("click", 3)]:
        out["schedule"][f"{act}_{t}"] = schedule(data["S"], f, act, t)
    ok = data["S"][data["S"].key.notna()]
    out["sensitivity_complete_key"] = test(ok, f, "immediate", "key", 2)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
